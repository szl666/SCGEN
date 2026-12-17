"""Joint affine-coordinate/isotropic-cell FIRE on one device.

u = r/s, H = s H0, t = N log(s), with N expressed as the numeric cell
preconditioner in Angstrom. The energy gradients are F_u = s P(F_r) and
F_t = -V tr(sigma)/N (ASE positive-tension stress). Isotropic scaling leaves
the Cartesian constraint tangent projector unchanged. The original fractional
affine position projection and wrapping are reused in the reference cell.
"""

import math
import time

import numpy as np
import torch

from scgen.device.device_relax import _sync, fire_types
from scgen.device.safe_device_relax import PREDICTION_ERROR, STATE_ERROR, _json_tensor

EV_A3_TO_GPA = 160.21766208


def isotropic_scale_force(stress, volume, cell_factor):
    """Negative energy derivative w.r.t. t=N log(s), not hydrostatic pressure."""
    return -volume * stress.diagonal(dim1=-2, dim2=-1).sum(-1) / cell_factor


class IsotropicFIRE:
    """One joint FIRE vector per structure; original affine projection retained."""

    def __init__(self, dynamics, case_ids, device="cpu"):
        BatchedFIRE, _ = fire_types()
        self.reference = r = BatchedFIRE(dynamics, case_ids, device=device)
        self.device, self.count = r.device, r.count
        self.cell_factor = r.natoms.to(torch.float64)
        self.log_coordinate = torch.zeros_like(self.cell_factor)
        self.velocity = torch.zeros((r.count, 3 * r.nmax + 1), dtype=torch.float64, device=r.device)

    @property
    def scale(self):
        return torch.exp(self.log_coordinate / self.cell_factor)

    @property
    def cell(self):
        return self.reference.cell * self.scale[:, None, None]

    @property
    def positions(self):
        return self.reference.positions * self.scale[:, None, None]

    def generalized_force(self, raw, stress):
        r = self.reference
        projected = r.project_forces(raw) * self.scale[:, None, None]
        volume = torch.linalg.det(self.cell).abs()
        scalar = isotropic_scale_force(stress, volume, self.cell_factor)
        return torch.cat((projected.flatten(1), scalar[:, None]), dim=1)

    def step(self, force, force_cap=1.0):
        """Joint ASE-style FIRE equations with the same .2 generalized maxstep.

        Cap all generalized components with one factor per structure, preserving
        the search direction. Only integration force is capped, never EFS or
        convergence metrics. Reference padding has zero force and velocity.
        """
        r = self.reference
        maximum = force.abs().amax(1)
        normalized = force / torch.where(maximum > 0, maximum, 1.0)[:, None]
        atom_norm = torch.linalg.vector_norm(normalized[:, :-1].reshape(r.positions.shape), dim=2).amax(
            1
        )
        unit_norm = torch.maximum(atom_norm, normalized[:, -1].abs())
        divisor = torch.where(unit_norm > 0, unit_norm, 1.0)
        clipped = maximum > force_cap / divisor
        capped = normalized * (force_cap / divisor)[:, None]
        force = torch.where(clipped[:, None], capped, force)
        force = torch.where(r.active[:, None], force, 0.0)
        velocity = self.velocity
        power = (force * velocity).sum(1)
        initialized = r.active & r.vel_initialized
        positive = initialized & (power > 0.0)
        negative = initialized & ~positive
        first = r.active & ~r.vel_initialized
        fnorm = torch.linalg.vector_norm(force, dim=1)
        vnorm = torch.linalg.vector_norm(velocity, dim=1)
        divisor = torch.where(positive, fnorm, 1.0)
        mixed = (1 - r.a[:, None]) * velocity + r.a[:, None] * force / divisor[:, None] * vnorm[:, None]
        velocity = torch.where(positive[:, None], mixed, velocity)
        velocity = torch.where((negative | first)[:, None], 0.0, velocity)
        grow = positive & (r.Nsteps > r.Nmin)
        dt = torch.where(grow, torch.minimum(r.dt * r.finc, r.dtmax), r.dt)
        dt = torch.where(negative, r.dt * r.fdec, dt)
        alpha = torch.where(grow, r.a * r.fa, r.a)
        alpha = torch.where(negative, r.astart, alpha)
        steps = torch.where(positive, r.Nsteps + 1, r.Nsteps)
        steps = torch.where(negative, 0, steps)
        velocity = velocity + dt[:, None] * force
        delta = dt[:, None] * velocity
        norm = torch.linalg.vector_norm(delta, dim=1)
        fraction = torch.where(norm > r.maxstep, r.maxstep / torch.where(norm > 0, norm, 1.0), 1.0)
        delta = delta * fraction[:, None]
        r.positions = r.project_positions(r.positions + delta[:, :-1].reshape(r.positions.shape))
        self.log_coordinate = torch.where(
            r.active, self.log_coordinate + delta[:, -1], self.log_coordinate
        )
        self.velocity = torch.where(r.active[:, None], velocity, self.velocity)
        for name, value in (("dt", dt), ("a", alpha), ("Nsteps", steps)):
            setattr(r, name, torch.where(r.active, value, getattr(r, name)))
        r.vel_initialized |= r.active
        r.nsteps += r.active.to(torch.int64)
        return clipped & r.active


def relax_isotropic_device_atoms(
    atoms_list, case_ids, backend, max_steps=200, fmax=0.01, *, force_cap=1.0, pressure_tolerance_GPa=0.1
):
    """Batched potential call per force check; one independent joint FIRE per ID."""
    from ase.optimize import FIRE
    from ase.stress import full_3x3_to_voigt_6_stress

    started = time.perf_counter()
    if (
        type(max_steps) is not int
        or max_steps < 0
        or len(atoms_list) != len(case_ids)
        or any(not math.isfinite(x) or x <= 0 for x in (fmax, force_cap, pressure_tolerance_GPa))
    ):
        raise ValueError("Matching inputs, nonnegative steps and finite positive thresholds required")
    metrics = dict(
        cell_mode="isotropic",
        pressure_tolerance_GPa=pressure_tolerance_GPa,
        cell_coordinate="t=N log(s); H=s H0; r=s u",
        force_cap=force_cap,
        convergence_force="unclipped projected atomic norm AND absolute hydrostatic pressure",
        trajectory_equivalence_established=False,
        device=backend.device,
        setup_seconds=0.0,
        evaluation_seconds=0.0,
        advance_seconds=0.0,
        export_seconds=0.0,
        calls=0,
        force_check_calls=0,
        failures=[],
        terminated=[],
        active_ids_per_call=[],
        force_clipped_steps=0,
        denominator=len(case_ids),
        input_ids=list(case_ids),
    )
    if not atoms_list:
        metrics["wall_seconds"] = time.perf_counter() - started
        return [], metrics
    if (
        backend.backend != "torchsim"
        or not callable(backend.model)
        or len(atoms_list) > backend.max_batch
        or sum(map(len, atoms_list)) > backend.max_atoms
    ):
        raise ValueError("Complete batch within an explicit single-device TorchSim backend required")
    atoms = [a.copy() for a in atoms_list]
    dynamics = [FIRE(a, logfile=None) for a in atoms]
    batch = IsotropicFIRE(dynamics, case_ids, backend.device)
    r = batch.reference
    _, DeviceBridge = fire_types()
    bridge = DeviceBridge(atoms, case_ids, device=backend.device)
    if not torch.equal(r.positions, bridge.initial_positions):
        raise ValueError("Bridge and optimizer initial geometry mismatch")
    for name in ("cell", "Jacobian", "Jacobian_inv", "Jcart", "Jcart_inv"):
        if not bool(torch.isfinite(getattr(r, name)).all()):
            raise ValueError("Nonfinite reference constraint: " + name)
    energy = torch.zeros(r.count, dtype=torch.float64, device=r.device)
    stress = torch.zeros((r.count, 3, 3), dtype=torch.float64, device=r.device)
    raw = torch.zeros_like(r.positions)
    projected = torch.zeros_like(raw)
    failures, history = {}, []
    clipped_count = torch.zeros_like(r.nsteps)

    def fail(mask, error, phase, fields):
        for i in torch.nonzero(mask & r.active).flatten().cpu().tolist():
            evidence, nonfinite = {}, {}
            for key, value in dict(positions=batch.positions, cell=batch.cell, **fields).items():
                evidence[key], bad = _json_tensor(value[i])
                if bad:
                    nonfinite[key] = bad
            packet = dict(
                id=case_ids[i],
                error=error,
                local_steps=int(r.nsteps[i]),
                diagnostics=dict(phase=phase, values=evidence, nonfinite=nonfinite),
            )
            failures[i] = packet
            metrics["failures"].append(packet)
            backend.metrics["failed_members"].append(dict(id=case_ids[i], error=error))
        r.retire(mask)
        # Quarantine only failed state carriers after preserving their evidence.
        for owner, name in (
            (batch, "log_coordinate"),
            (batch, "velocity"),
            (r, "positions"),
            (r, "const_shift"),
            (r, "dt"),
            (r, "a"),
        ):
            value = getattr(owner, name)
            chosen = mask.reshape((-1,) + (1,) * (value.ndim - 1))
            setattr(owner, name, torch.where(chosen & ~torch.isfinite(value), 0.0, value))

    _sync(r.device)
    metrics["setup_seconds"] = time.perf_counter() - started
    loop_start = time.perf_counter()
    for check in range(max_steps + 1):
        finite = (
            torch.isfinite(batch.positions).all(dim=(1, 2))
            & torch.isfinite(batch.cell).all(dim=(1, 2))
            & (batch.scale > 0)
            & torch.isfinite(batch.velocity).all(1)
            & torch.isfinite(r.const_shift).all(1)
            & torch.isfinite(r.dt)
            & (r.dt > 0)
        )
        fail(
            r.active & ~finite,
            STATE_ERROR,
            "state",
            dict(velocity=batch.velocity, log_scale=batch.log_coordinate),
        )
        count = r.active_indices.numel()
        if not count:
            break
        history.append(r.active.clone())
        backend.metrics["calls"] += 1
        backend.metrics["batch_sizes"][str(count)] += 1
        tick = time.perf_counter()
        try:
            # TorchSim stores COLUMN cell vectors, ASE stores ROW vectors.
            bridge.cell = batch.cell.transpose(1, 2).contiguous()
            state, selection = bridge.pack(batch.positions, r.active)
            prediction = backend.model(state)
            for key, shape in dict(
                energy=(count,), forces=state.positions.shape, stress=(count, 3, 3)
            ).items():
                value = prediction[key]
                if (
                    not isinstance(value, torch.Tensor)
                    or value.shape != shape
                    or value.dtype != torch.float64
                    or value.device != r.device
                ):
                    raise ValueError("Unexpected model " + key + " contract")
            observed = torch.zeros_like(raw)
            observed[selection.atom_slots, selection.atom_indices] = prediction["forces"].detach()
            energy[selection.slots] = prediction["energy"].detach()
            stress[selection.slots] = prediction["stress"].detach()
            raw = torch.where(r.active[:, None, None], observed, raw)
            finite = (
                torch.isfinite(energy)
                & torch.isfinite(raw).all(dim=(1, 2))
                & torch.isfinite(stress).all(dim=(1, 2))
            )
            fail(
                r.active & ~finite,
                PREDICTION_ERROR,
                "potential_prediction",
                dict(energy=energy, forces=raw, stress=stress),
            )
            backend.metrics["structures"] += count
        finally:
            elapsed = time.perf_counter() - tick
            metrics["evaluation_seconds"] += elapsed
            backend.metrics["evaluation_seconds"] += elapsed
            metrics["force_check_calls"] += 1
            metrics["calls"] += 1
        tick = time.perf_counter()
        safe_raw = torch.where(r.active[:, None, None], raw, 0.0)
        safe_stress = torch.where(r.active[:, None, None], stress, 0.0)
        current_projected = r.project_forces(safe_raw)
        projected = torch.where(r.active[:, None, None], current_projected, projected)
        force = batch.generalized_force(safe_raw, safe_stress)
        fail(
            r.active & ~torch.isfinite(force).all(1), STATE_ERROR, "generalized_force", dict(force=force)
        )
        force = torch.where(r.active[:, None], force, 0.0)
        f = torch.linalg.vector_norm(current_projected, dim=2).amax(1)
        pressure = -safe_stress.diagonal(dim1=1, dim2=2).sum(1) / 3 * EV_A3_TO_GPA
        converged = r.active & (f < fmax) & (pressure.abs() < pressure_tolerance_GPa)
        exhausted = r.active & ~converged & (r.nsteps >= max_steps)
        r.converged |= converged
        r.retire(converged | exhausted)
        clipped_count += batch.step(force, force_cap).to(torch.int64)
        metrics["advance_seconds"] += time.perf_counter() - tick
    _sync(r.device)
    metrics["loop_seconds"] = time.perf_counter() - loop_start
    if bool(r.active.any()):
        raise RuntimeError("Active optimizer remained after full force-check budget")
    tick = time.perf_counter()
    arrays = {
        key: value.detach().cpu().numpy().copy()
        for key, value in dict(
            positions=batch.positions,
            cell=batch.cell,
            velocity=batch.velocity,
            shift=r.const_shift,
            energy=energy,
            forces=raw,
            stress=stress,
            projected=projected,
            steps=r.nsteps,
            converged=r.converged,
            dt=r.dt,
            alpha=r.a,
            count=r.Nsteps,
            scale=batch.scale,
        ).items()
    }
    metrics["active_ids_per_call"] = (
        [[case_ids[i] for i in np.flatnonzero(mask)] for mask in torch.stack(history).cpu().numpy()]
        if history
        else []
    )
    metrics["force_clipped_steps"] = int(clipped_count.sum())
    packets = []
    for i, case_id in enumerate(case_ids):
        if i in failures:
            packets.append(failures[i])
            metrics["terminated"].append(
                dict(id=case_id, reason="numerical_trial_failed", local_steps=failures[i]["local_steps"])
            )
            continue
        n = len(atoms[i])
        steps = int(arrays["steps"][i])
        sigma = arrays["stress"][i]
        pressure = -float(np.trace(sigma)) / 3 * EV_A3_TO_GPA
        packet = dict(
            id=case_id,
            positions=arrays["positions"][i, :n].copy(),
            cell=arrays["cell"][i].copy(),
            cell_mode="isotropic",
            scale=float(arrays["scale"][i]),
            pressure_GPa=pressure,
            pressure_tolerance_GPa=pressure_tolerance_GPa,
            const_shift=arrays["shift"][i, : 3 * n].copy(),
            local_steps=steps,
            converged=bool(arrays["converged"][i]),
            velocity=arrays["velocity"][i, : 3 * n].copy() if steps else None,
            scale_velocity=float(arrays["velocity"][i, -1]),
            velocity_convention="reference u velocity, joint FIRE; never resumed by atomic ASE FIRE",
            dt=float(arrays["dt"][i]),
            a=float(arrays["alpha"][i]),
            Nsteps=int(arrays["count"][i]),
            last_evaluation=dict(
                energy=float(arrays["energy"][i]),
                free_energy=float(arrays["energy"][i]),
                forces=arrays["forces"][i, :n].copy(),
                stress=full_3x3_to_voigt_6_stress(sigma).copy(),
            ),
        )
        packets.append(packet)
        metrics["terminated"].append(
            dict(
                id=case_id,
                reason="converged" if packet["converged"] else "max_steps",
                local_steps=steps,
                terminal_raw_fmax=float(np.linalg.norm(arrays["forces"][i, :n], axis=1).max()),
                terminal_projected_fmax=float(np.linalg.norm(arrays["projected"][i, :n], axis=1).max()),
                terminal_energy=packet["last_evaluation"]["energy"],
                pressure_GPa=pressure,
                scale=packet["scale"],
            )
        )
    metrics["export_seconds"] = time.perf_counter() - tick
    metrics["wall_seconds"] = time.perf_counter() - started
    return packets, metrics
