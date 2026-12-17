"""FIRE with independent timesteps, velocities and projections per structure."""

import re

import numpy as np
import torch
from ase.constraints import FixScaledParametricRelations
from ase.optimize import FIRE
from ase.optimize.optimize import OptimizableAtoms


class BatchedFIRE:
    """Fixed-cell original-ASE-equation state, padded once at initialization.

    Only exact original FIRE/OptimizableAtoms and one original full-system
    FixScaledParametricRelations are supported. Inputs to hot methods must be
    finite float64 tensors on the state device, in full-slot physical atom
    order. Callers must not modify the owned geometry or constant matrices.
    No autograd graph is needed: inputs must not require gradients.
    A future driver must check positions are finite before invoking a potential:
    full-rank fixed cells do not guarantee every solve result stays finite.

    `step` is an explicit, unconverged-checked step-body replay. `advance`
    checks strict projected atom-force convergence, then the maximum actual
    steps, then takes one step for the remaining systems. Call again with the
    final geometry's force to check convergence at the cap. No forces are
    cached across geometries. `state_at` is CPU diagnostic export only.
    """

    def __init__(self, dynamics, case_ids, device="cpu", input_ids=None):
        device_name = str(device)
        if re.fullmatch(r"cpu|cuda:[0-9]+", device_name) is None:
            raise ValueError(
                "device must be cpu or an explicit cuda:N index; never automatic CUDA selection"
            )
        case_ids = list(case_ids)
        input_ids = list(case_ids if input_ids is None else input_ids)
        if any(type(i) is not int or not -(2**63) <= i < 2**63 for i in case_ids + input_ids):
            raise ValueError(
                "IDs must be exact Python integers representable by int64, never bool/coerced values"
            )
        if not dynamics or len(dynamics) != len(case_ids) or len(set(case_ids)) != len(case_ids):
            raise ValueError("Nonempty dynamics and unique corresponding IDs required")
        self.input_ids = input_ids
        if len(set(self.input_ids)) != len(self.input_ids) or not set(case_ids) <= set(self.input_ids):
            raise ValueError("Input denominator must include every prepared ID exactly once")
        self.empty_ids = [i for i in self.input_ids if i not in set(case_ids)]
        self.device = torch.device(device_name)
        self.count = len(dynamics)
        self.nmax = max(len(d.atoms) for d in dynamics)
        dimensions = []
        for dyn in dynamics:
            if type(dyn) is not FIRE or type(dyn.optimizable) is not OptimizableAtoms:
                raise ValueError("Only original FIRE + OptimizableAtoms supported")
            if dyn.downhill_check or dyn.position_reset_callback is not None:
                raise ValueError("Downhill and callback variants are not implemented")
            at = dyn.atoms
            if len(at.constraints) != 1 or type(at.constraints[0]) is not FixScaledParametricRelations:
                raise ValueError("Exactly one original scaled parametric constraint required")
            c = at.constraints[0]
            if at.cell.rank != 3 or len(at) == 0 or sorted(c.indices.tolist()) != list(range(len(at))):
                raise ValueError("Only full-rank fixed cell and full atom-index permutation supported")
            if c.use_cell or c.Jacobian.shape[0] != 3 * len(at):
                raise ValueError("Only atomic-coordinate constraints supported")
            dimensions.append(c.Jacobian.shape[1])
        self.mmax = max(dimensions)
        size = self.count, self.nmax, 3
        coords = self.nmax * 3
        values = dict(
            positions=np.zeros(size),
            vel=np.zeros(size),
            cell=np.zeros((self.count, 3, 3)),
            Jacobian=np.zeros((self.count, coords, self.mmax)),
            Jacobian_inv=np.zeros((self.count, self.mmax, coords)),
            Jcart=np.zeros((self.count, coords, self.mmax)),
            Jcart_inv=np.zeros((self.count, self.mmax, coords)),
            const_shift=np.zeros((self.count, coords)),
        )
        indices = np.tile(np.arange(self.nmax), (self.count, 1))
        natoms, initialized = [], []
        for i, dyn in enumerate(dynamics):
            at, c = dyn.atoms, dyn.atoms.constraints[0]
            n, m = len(at), dimensions[i]
            natoms.append(n)
            values["positions"][i, :n] = at.positions
            values["cell"][i] = at.cell.array
            values["Jacobian"][i, : 3 * n, :m] = c.Jacobian
            values["Jacobian_inv"][i, :m, : 3 * n] = c.Jacobian_inv
            values["const_shift"][i, : 3 * n] = c.const_shift
            indices[i, :n] = c.indices
            # Exact original NumPy preparation, not a Torch inverse/refit or
            # collapsed force projection; fixed cells make this time invariant.
            block = np.zeros((3 * n, 3 * n))
            for atom in range(n):
                block[3 * atom : 3 * (atom + 1), 3 * atom : 3 * (atom + 1)] = at.cell.T
            jc = block @ c.Jacobian
            ji = np.linalg.inv(jc.T @ jc) @ jc.T
            values["Jcart"][i, : 3 * n, :m] = jc
            values["Jcart_inv"][i, :m, : 3 * n] = ji
            initialized.append(dyn.vel is not None)
            if dyn.vel is not None:
                values["vel"][i, :n] = np.asarray(dyn.vel).reshape(n, 3)
        for name, value in values.items():
            setattr(self, name, torch.tensor(value, dtype=torch.float64, device=self.device))
        self.indices = torch.tensor(indices, dtype=torch.int64, device=self.device)
        self.inverse_indices = torch.tensor(
            np.argsort(indices, axis=1), dtype=torch.int64, device=self.device
        )
        self.natoms = torch.tensor(natoms, dtype=torch.int64, device=self.device)
        self.atom_mask = torch.arange(self.nmax, device=self.device)[None, :] < self.natoms[:, None]
        self.case_ids = torch.tensor(case_ids, dtype=torch.int64, device=self.device)
        self.active = torch.ones(self.count, dtype=torch.bool, device=self.device)
        self.converged = torch.zeros_like(self.active)
        self.termination = torch.zeros(self.count, dtype=torch.int64, device=self.device)
        self.vel_initialized = torch.tensor(initialized, dtype=torch.bool, device=self.device)
        self.nsteps = torch.tensor([d.nsteps for d in dynamics], dtype=torch.int64, device=self.device)
        self.Nsteps = torch.tensor([d.Nsteps for d in dynamics], dtype=torch.int64, device=self.device)
        self.Nmin = torch.tensor([d.Nmin for d in dynamics], dtype=torch.int64, device=self.device)
        self.last_power = torch.full(
            (self.count,), float("nan"), dtype=torch.float64, device=self.device
        )
        for name in ["dt", "dtmax", "maxstep", "finc", "fdec", "astart", "fa", "a"]:
            setattr(
                self,
                name,
                torch.tensor(
                    [getattr(d, name) for d in dynamics], dtype=torch.float64, device=self.device
                ),
            )

    @property
    def active_ids(self):
        # Optional external selection; not used by the fixed-shape hot step.
        # Boolean indexing can itself synchronize dynamic sizes on CUDA.
        return self.case_ids[self.active]

    @property
    def active_indices(self):
        return torch.nonzero(self.active, as_tuple=False).flatten()

    def _check_tensor(self, value):
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != self.positions.shape
            or value.dtype != torch.float64
            or value.device != self.device
            or value.requires_grad
        ):
            raise ValueError(
                "Expected detached, full-slot float64 geometry/force tensor on state device"
            )

    def project_forces(self, raw):
        self._check_tensor(raw)
        force = torch.where(self.atom_mask[:, :, None], raw, 0.0).flatten(1)
        # Keep both original matrix products separately, in their original order.
        reduced = torch.bmm(self.Jcart.transpose(1, 2), force[:, :, None])
        projected = torch.bmm(self.Jcart_inv.transpose(1, 2), reduced).reshape(self.positions.shape)
        return torch.gather(projected, 1, self.inverse_indices[:, :, None].expand(-1, -1, 3))

    def project_positions(self, proposed):
        self._check_tensor(proposed)
        permuted = torch.gather(proposed, 1, self.indices[:, :, None].expand(-1, -1, 3))
        # linalg.solve_ex(check_errors=False) has the same solve equation but
        # avoids solve's CUDA error-check CPU synchronization. Full-rank cells
        # were checked at setup; no epsilon or corrected answer is introduced.
        scaled, _ = torch.linalg.solve_ex(
            self.cell.transpose(1, 2), permuted.transpose(1, 2), check_errors=False
        )
        scaled = scaled.transpose(1, 2).flatten(1)
        reduced = torch.bmm(self.Jacobian_inv, (scaled - self.const_shift)[:, :, None])
        projected = (torch.bmm(self.Jacobian, reduced).squeeze(2) + self.const_shift).reshape(
            self.positions.shape
        )
        cartesian = torch.bmm(projected, self.cell)
        fractional, _ = torch.linalg.solve_ex(
            self.cell.transpose(1, 2), cartesian.transpose(1, 2), check_errors=False
        )
        fractional = fractional.transpose(1, 2)
        wrapped = (fractional % 1.0) % 1.0
        shift = self.const_shift + torch.round(wrapped - fractional).flatten(1)
        self.const_shift = torch.where(self.active[:, None], shift, self.const_shift)
        cartesian = torch.bmm(wrapped, self.cell)
        physical = torch.gather(cartesian, 1, self.inverse_indices[:, :, None].expand(-1, -1, 3))
        physical = torch.where(self.atom_mask[:, :, None], physical, 0.0)
        return torch.where(self.active[:, None, None], physical, self.positions)

    def retire(self, mask):
        if (
            not isinstance(mask, torch.Tensor)
            or mask.shape != self.active.shape
            or mask.dtype != torch.bool
            or mask.device != self.device
        ):
            raise ValueError("Retirement requires a full-slot boolean mask on state device")
        self.active = self.active & ~mask

    def step(self, projected_force):
        self._check_tensor(projected_force)
        force = torch.where(
            (self.active[:, None] & self.atom_mask)[:, :, None], projected_force, 0.0
        ).flatten(1)
        velocity = self.vel.flatten(1)
        power = torch.bmm(force[:, None, :], velocity[:, :, None]).flatten()
        initialized = self.active & self.vel_initialized
        positive = initialized & (power > 0.0)
        negative = initialized & ~positive
        first = self.active & ~self.vel_initialized
        force2 = torch.bmm(force[:, None, :], force[:, :, None]).flatten()
        vel2 = torch.bmm(velocity[:, None, :], velocity[:, :, None]).flatten()
        # Substitute only denominators of nonselected branches, never an epsilon
        # or altered denominator for the positive FIRE branch actually taken.
        denominator = torch.where(positive, torch.sqrt(force2), 1.0)
        mixed = (1.0 - self.a[:, None]) * velocity + self.a[:, None] * force / denominator[
            :, None
        ] * torch.sqrt(vel2)[:, None]
        velocity = torch.where(positive[:, None], mixed, velocity)
        velocity = torch.where(negative[:, None], velocity * 0.0, velocity)
        velocity = torch.where(first[:, None], torch.zeros_like(velocity), velocity)
        grow = positive & (self.Nsteps > self.Nmin)
        dt = torch.where(grow, torch.minimum(self.dt * self.finc, self.dtmax), self.dt)
        dt = torch.where(negative, self.dt * self.fdec, dt)
        a = torch.where(grow, self.a * self.fa, self.a)
        a = torch.where(negative, self.astart, a)
        nsteps = torch.where(positive, self.Nsteps + 1, self.Nsteps)
        nsteps = torch.where(negative, 0, nsteps)
        velocity = velocity + dt[:, None] * force
        dr = dt[:, None] * velocity
        normdr = torch.sqrt(torch.bmm(dr[:, None, :], dr[:, :, None]).flatten())
        clipping = normdr > self.maxstep
        denominator = torch.where(clipping, normdr, 1.0)
        clipped = self.maxstep[:, None] * dr / denominator[:, None]
        dr = torch.where(clipping[:, None], clipped, dr)
        positions = self.project_positions(self.positions + dr.reshape(self.positions.shape))
        self.positions = torch.where(self.active[:, None, None], positions, self.positions)
        self.vel = torch.where(self.active[:, None, None], velocity.reshape(self.vel.shape), self.vel)
        self.dt = torch.where(self.active, dt, self.dt)
        self.a = torch.where(self.active, a, self.a)
        self.Nsteps = torch.where(self.active, nsteps, self.Nsteps)
        self.last_power = torch.where(initialized, power, self.last_power)
        self.vel_initialized = self.vel_initialized | self.active
        self.nsteps = self.nsteps + self.active.to(torch.int64)

    def advance(self, raw, fmax=0.01, max_steps=200):
        self._check_tensor(raw)
        if fmax <= 0.0 or not np.isfinite(fmax) or type(max_steps) is not int or max_steps < 0:
            raise ValueError("Finite positive fmax and nonnegative integer max_steps required")
        projected = self.project_forces(raw)
        maximum = torch.linalg.vector_norm(projected, dim=2).amax(dim=1)
        converged = self.active & (maximum < fmax)
        exhausted = self.active & ~converged & (self.nsteps >= max_steps)
        self.converged = self.converged | converged
        self.termination = torch.where(converged, 1, self.termination)
        self.termination = torch.where(exhausted, 2, self.termination)
        self.retire(converged | exhausted)
        self.step(projected)
        return projected

    def state_at(self, index):
        """Explicit CPU export for tests/audits; never called in tensor step."""
        n = int(self.natoms[index].cpu())
        result = {
            name: getattr(self, name)[index].detach().cpu().numpy().copy()
            for name in [
                "case_ids",
                "active",
                "converged",
                "termination",
                "vel_initialized",
                "nsteps",
                "Nsteps",
                "Nmin",
                "dt",
                "dtmax",
                "maxstep",
                "finc",
                "fdec",
                "astart",
                "fa",
                "a",
                "last_power",
            ]
        }
        result.update(
            positions=self.positions[index, :n].cpu().numpy().copy(),
            vel=self.vel[index, :n].cpu().numpy().copy(),
            const_shift=self.const_shift[index, : 3 * n].cpu().numpy().copy(),
        )
        return result
