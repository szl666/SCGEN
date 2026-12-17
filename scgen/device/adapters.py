"""Optional model adapters for the packed TorchSim energy, force and stress interface."""

import os
from collections.abc import Callable
from typing import NamedTuple

import numpy as np


def _split(state):
    """Per-system index ranges of a packed SimState (system_idx is sorted)."""
    import torch

    n = int(state.cell.shape[0])
    counts = torch.bincount(state.system_idx, minlength=n).tolist()
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)
    return n, offsets


def _row_cells(state):
    """TorchSim stores lattice vectors as columns; ASE/nvalchemi take rows."""
    return state.cell.transpose(-1, -2)


class MenaModel:
    """Mena's batched evaluator (host ASE Atoms in) as model(SimState)."""

    def __init__(self, calc):
        from lam4.calc.batched import eval_batch_frames

        self.calc, self.eval_batch_frames = calc, eval_batch_frames

    def __call__(self, state):
        import torch
        from ase import Atoms
        from ase.stress import voigt_6_to_full_3x3_stress

        n, offsets = _split(state)
        positions = state.positions.detach().cpu().numpy()
        numbers = state.atomic_numbers.detach().cpu().numpy()
        cells = _row_cells(state).detach().cpu().numpy()
        pbc = state.pbc.detach().cpu().numpy().reshape(-1)
        pbc = np.broadcast_to(pbc, (3,)) if pbc.size in (1, 3) else pbc
        atoms = [
            Atoms(
                numbers=numbers[offsets[k] : offsets[k + 1]],
                positions=positions[offsets[k] : offsets[k + 1]],
                cell=cells[k],
                pbc=pbc,
            )
            for k in range(n)
        ]
        rows = self.eval_batch_frames(
            self.calc,
            atoms,
            properties=("energy", "forces", "stress"),
            max_atoms=1 << 20,
            max_batch=1 << 20,
        )
        stress = []
        for r in rows:
            s = np.asarray(r["stress"], dtype=np.float64)
            stress.append(voigt_6_to_full_3x3_stress(s) if s.shape == (6,) else s.reshape(3, 3))
        device = state.positions.device

        def as_tensor(x):
            return torch.as_tensor(np.asarray(x, dtype=np.float64), device=device)

        return dict(
            energy=as_tensor([r["energy"] for r in rows]),
            forces=as_tensor(np.concatenate([np.asarray(r["forces"]) for r in rows])),
            stress=as_tensor(np.stack(stress)),
        )


class DPAModel:
    """deepmd-kit DPA4Wrapper on an nvalchemi Batch, rebuilt with its neighbour list every call."""

    def __init__(self, wrapper, device_name):
        from nvalchemi.data import AtomicData, Batch
        from nvalchemi.neighbors import compute_neighbors

        self.wrapper, self.device_name = wrapper, device_name
        self.AtomicData, self.Batch, self.compute_neighbors = AtomicData, Batch, compute_neighbors

    def __call__(self, state):
        import torch

        n, offsets = _split(state)
        positions = state.positions.to(torch.float32)
        cells = _row_cells(state).to(torch.float32)
        pbc = state.pbc.reshape(-1).expand(3) if state.pbc.numel() in (1, 3) else state.pbc
        data = [
            self.AtomicData(
                atomic_numbers=state.atomic_numbers[offsets[k] : offsets[k + 1]].to(torch.long),
                positions=positions[offsets[k] : offsets[k + 1]],
                cell=cells[k][None],
                pbc=pbc.reshape(1, 3),
            )
            for k in range(n)
        ]
        batch = self.Batch.from_data_list(data, device=self.device_name)
        self.compute_neighbors(batch, config=self.wrapper.model_config.neighbor_config)
        out = self.wrapper(batch)
        # Convert the wrapper's compressive-positive stress to ASE's sign convention.
        return dict(energy=out["energy"].reshape(-1), forces=out["forces"], stress=-out["stress"])


class GraceSpeciesBuckets:
    """Group systems by species to reuse spline tables within GPU indexing limits."""

    def __init__(self, model, limit):
        import grace_runtime.torchsim as gt

        self.model, self.limit, self.gt = model, int(limit), gt
        self.buckets = []

    def _evaluate(self, state, bucket):
        # Scope the runtime's spline-table key to this call in the GPU worker.
        original = self.gt._species_from_z
        self.gt._species_from_z = lambda zs: original(sorted(self.buckets[bucket]))
        try:
            return self.model(state)
        finally:
            self.gt._species_from_z = original

    def _bucket(self, elements):
        for k, b in enumerate(self.buckets):
            if elements <= b:
                return k
        # Least growth first, then the fullest bucket: few buckets, so few sub-calls per call.
        grow = [
            (len(elements - b), -len(b), k)
            for k, b in enumerate(self.buckets)
            if len(b | elements) <= self.limit
        ]
        if grow:
            k = min(grow)[2]
            self.buckets[k] |= elements
            return k
        if len(elements) > self.limit:
            raise ValueError(
                f"{len(elements)} elements in one structure exceed the bucket limit {self.limit}"
            )
        self.buckets.append(set(elements))
        return len(self.buckets) - 1

    def __call__(self, state):
        import torch
        from torch_sim.state import SimState

        n, offsets = _split(state)
        numbers = state.atomic_numbers.tolist()
        sets = [frozenset(numbers[offsets[k] : offsets[k + 1]]) for k in range(n)]
        for elements in sorted(set(sets), key=len, reverse=True):  # new compositions, largest first
            self._bucket(elements)
        groups = {}
        for k in range(n):
            groups.setdefault(self._bucket(sets[k]), []).append(k)
        if len(groups) == 1:
            return self._evaluate(state, next(iter(groups)))
        device = state.positions.device
        energy = torch.empty(n, dtype=torch.float64, device=device)
        forces = torch.empty((len(numbers), 3), dtype=torch.float64, device=device)
        stress = torch.empty((n, 3, 3), dtype=torch.float64, device=device)
        for b, systems in groups.items():
            counts = [offsets[k + 1] - offsets[k] for k in systems]
            atoms = torch.cat([torch.arange(offsets[k], offsets[k + 1]) for k in systems]).to(device)
            index = torch.tensor(systems, device=device)
            sub = SimState(
                positions=state.positions[atoms],
                masses=state.masses[atoms],
                cell=state.cell[index],
                pbc=state.pbc,
                atomic_numbers=state.atomic_numbers[atoms],
                system_idx=torch.repeat_interleave(
                    torch.arange(len(systems), device=device), torch.tensor(counts, device=device)
                ),
            )
            out = self._evaluate(sub, b)
            energy[index] = out["energy"].reshape(-1).to(torch.float64)
            forces[atoms] = out["forces"].to(torch.float64)
            stress[index] = out["stress"].reshape(-1, 3, 3).to(torch.float64)
        return dict(energy=energy, forces=forces, stress=stress)


def _nequip(weights, device):
    import torch
    from nequip.integrations.torchsim import NequIPTorchSimCalc

    # Compressed scale trials can exceed the default neighbor matrix capacity.
    # Size the temporary buffer without changing the model cutoff or the weights.
    options = {"neighborlist_backend_kwargs": {"max_neighbors": 1024}}
    if "SCGEN_NEQUIP_MAX_NEIGHBORS" in os.environ:
        capacity = int(os.environ["SCGEN_NEQUIP_MAX_NEIGHBORS"])
        if capacity < 1:
            raise ValueError("SCGEN_NEQUIP_MAX_NEIGHBORS must be positive")
        options["neighborlist_backend_kwargs"] = {"max_neighbors": capacity}
    model = NequIPTorchSimCalc.from_compiled_model(
        weights, device="cuda" if device.startswith("cuda") else device, **options
    )
    dtype = getattr(model, "dtype", torch.float32)
    return model, dtype


def _mattersim(weights, device):
    import torch
    from mattersim.forcefield.potential import Potential
    from mattersim.torchsim import get_torchsim_wrapper

    potential = Potential.from_checkpoint(load_path=weights, device=device, load_training_state=False)
    # Build neighbors in double precision. The wrapper casts the features itself.
    return get_torchsim_wrapper(potential=potential, device=device, max_neighbors=0), torch.float64


def _grace(weights, device, *, limit=80, spline=None, chunksize="auto"):
    import grace_runtime
    import torch
    from grace_runtime.torchsim import GRACERuntimeModel

    opts = {} if spline is None else {"spline": spline}
    raw = grace_runtime.Model(weights, **opts)
    model = GRACERuntimeModel(raw, device=device, chunksize=chunksize)
    return GraceSpeciesBuckets(model, limit), torch.float64


def _grace_3l(weights, device):
    # Bound the radial and neighbor tables for the larger model.
    return _grace(weights, device, limit=51, spline=128, chunksize=256)


def _orb(weights, device):
    import torch
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.orb_torchsim import OrbTorchSimModel

    model, adapter = pretrained.orb_v3_conservative_inf_mpa(
        weights_path=weights, device=device, precision="float32-high", compile=None
    )
    return OrbTorchSimModel(model, adapter, device=device), torch.float32


def _mace(weights, device):
    import torch
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    return MaceTorchSimModel(
        weights, device=torch.device(device), dtype=torch.float32, enable_cueq=False, compile_mode=None
    ), torch.float32


def _sevennet(weights, device):
    import torch
    from sevenn.torchsim import SevenNetModel

    return SevenNetModel(
        weights, modal="mpa", enable_cueq=False, device=device, dtype=torch.float32
    ), torch.float32


def _matris(weights, device):
    import torch
    from matris.applications.torchsim import MatRISTorchSimModel

    return MatRISTorchSimModel(
        weights, device=device, mode="fast", target="efs", activation_checkpoint=False
    ), torch.float32


def _hyff(weights, device):
    import torch
    from hyff.torchsim import HyFFTorchSimModel

    return HyFFTorchSimModel(
        weights,
        device=device,
        dtype=torch.float32,
        compute_forces=True,
        compute_stress=True,
        engine="eager",
        precision="fp32",
    ), torch.float32


def _mena(weights, device):
    import torch
    from mena_app import calculator

    return MenaModel(calculator(weights, device=device, dtype="float32", lot="mp_pbe")), torch.float64


def _dpa(weights, device):
    import torch
    from deepmd.pt.nvalchemi import DPA4Wrapper

    name = "cuda" if device.startswith("cuda") else device
    wrapper = DPA4Wrapper.from_checkpoint(weights, device=torch.device(name), compute_stress=True)
    return DPAModel(wrapper, name), torch.float64


class Adapter(NamedTuple):
    build: Callable
    runtime: str
    default_model: str | None = None


DEFAULT_POTENTIAL = "nequip-oam-l"
POTENTIALS = {
    DEFAULT_POTENTIAL: Adapter(_nequip, "nequip (compiled batch model)"),
    "nequip-oam-xl": Adapter(_nequip, "nequip (compiled batch model)"),
    "mattersim-1m": Adapter(_mattersim, "mattersim"),
    "mattersim-5m": Adapter(_mattersim, "mattersim"),
    "grace-2l-oam-l": Adapter(_grace, "grace-runtime (Kokkos export)"),
    "grace-3l-oam-l": Adapter(_grace_3l, "grace-runtime (Kokkos export)"),
    "orb-v3": Adapter(_orb, "orb-models"),
    "mace-mpa-0": Adapter(_mace, "mace-torch"),
    "sevennet-mf-ompa": Adapter(_sevennet, "sevenn"),
    "matris-10m-oam": Adapter(_matris, "matris"),
    "hyff-mat-pro": Adapter(_hyff, "hyff", "mat-pro"),
    "mena-lam-6": Adapter(_mena, "mena_app and lam4", "lam6-v1"),
    "dpa-4.1-air-oam": Adapter(_dpa, "deepmd-kit with nvalchemi"),
}
