"""Pack active atoms into TorchSim state without padding or retired systems."""

from typing import NamedTuple

import torch
from torch_sim.io import atoms_to_state
from torch_sim.state import SimState


class Selection(NamedTuple):
    slots: torch.Tensor
    case_ids: torch.Tensor
    atom_slots: torch.Tensor
    atom_indices: torch.Tensor


class DeviceBridge:
    def __init__(self, atoms, case_ids, *, device="cpu"):
        if not atoms or len(atoms) != len(case_ids):
            raise ValueError("Nonempty matching atoms and original IDs required")
        if any(type(i) is not int for i in case_ids) or len(set(case_ids)) != len(case_ids):
            raise ValueError("Unique original integer IDs required")
        if any(len(a) == 0 for a in atoms):
            raise ValueError("Empty structures are not supported")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda") or (
            self.device.type == "cuda" and self.device.index is None
        ):
            raise ValueError("Explicit cpu or cuda:N required")
        initial = atoms_to_state(atoms, device=self.device, dtype=torch.float64)
        self.count, self.max_atoms = len(atoms), max(map(len, atoms))
        self.case_ids = torch.tensor(case_ids, dtype=torch.int64, device=self.device)
        counts = torch.tensor(list(map(len, atoms)), device=self.device)
        self.real = torch.arange(self.max_atoms, device=self.device)[None, :] < counts[:, None]
        self.cell, self.pbc = initial.cell.clone(), initial.pbc.clone()
        self.numbers = torch.zeros(
            self.real.shape, dtype=initial.atomic_numbers.dtype, device=self.device
        )
        self.masses = torch.zeros(self.real.shape, dtype=torch.float64, device=self.device)
        self.initial_positions = torch.zeros(
            (*self.real.shape, 3), dtype=torch.float64, device=self.device
        )
        self.numbers[self.real] = initial.atomic_numbers
        self.masses[self.real] = initial.masses
        self.initial_positions[self.real] = initial.positions

    def pack(self, positions, active):
        if (
            positions.shape != self.initial_positions.shape
            or positions.dtype != torch.float64
            or positions.device != self.device
        ):
            raise ValueError("Full-slot float64 positions on the bridge device required")
        if active.shape != (self.count,) or active.dtype != torch.bool or active.device != self.device:
            raise ValueError("Full-slot boolean active mask on the bridge device required")
        slots = active.nonzero(as_tuple=True)[0]
        if slots.numel() == 0:
            return None, None
        atom_slots, atom_indices = (self.real & active[:, None]).nonzero(as_tuple=True)
        selected_positions = positions[atom_slots, atom_indices]
        if not bool(torch.isfinite(selected_positions).all()):
            raise FloatingPointError("Nonfinite active real-atom positions")
        # Keep original relative order, relabel only the packed model system_idx.
        packed_system = active.to(torch.int64).cumsum(0) - 1
        state = SimState(
            positions=selected_positions,
            masses=self.masses[atom_slots, atom_indices],
            cell=self.cell[slots],
            pbc=self.pbc.clone(),
            atomic_numbers=self.numbers[atom_slots, atom_indices],
            system_idx=packed_system[atom_slots],
        )
        return state, Selection(slots, self.case_ids[slots], atom_slots, atom_indices)

    def evaluate(self, positions, active, model):
        state, selected = self.pack(positions, active)
        if state is None:
            return None
        values = model(state)  # Original full E/F/stress wrapper; no no_grad/inference_mode.
        shapes = {
            "energy": (selected.slots.numel(),),
            "forces": state.positions.shape,
            "stress": (selected.slots.numel(), 3, 3),
        }
        for key, shape in shapes.items():
            value = values.get(key)
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != shape
                or value.device != self.device
                or value.dtype != torch.float64
            ):
                raise ValueError(f"Original float64 wrapper {key} shape/device/dtype required")
        if not bool(torch.stack([torch.isfinite(values[k]).all() for k in shapes]).all()):
            raise FloatingPointError("Nonfinite potential energy, forces or stress")
        # Dense raw forces are an internal padded carrier, NEVER model input.
        force = torch.zeros_like(positions)
        force[selected.atom_slots, selected.atom_indices] = values["forces"].detach()
        return dict(
            selection=selected,
            forces=force,
            energy=values["energy"].detach(),
            stress=values["stress"].detach(),
        )
