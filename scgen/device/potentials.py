"""NequIP-OAM-L TorchSim integration."""

import os
import time
from collections import Counter

import numpy as np

COVERAGE_CUTOFF = 5.0


def partition_atoms(atoms, max_batch, max_atoms):
    if min(max_batch, max_atoms) < 1:
        raise ValueError("Positive batch and atom limits required")
    group, count = [], 0
    for a in atoms:
        if group and (len(group) >= max_batch or count + len(a) > max_atoms):
            yield group
            group, count = [], 0
        group.append(a)
        count += len(a)
    if group:
        yield group


class Float64Model:
    """model(SimState) -> float64 energy/forces/stress on the input device."""

    def __init__(self, model, dtype, name, coverage_cutoff=COVERAGE_CUTOFF):
        self.model, self.dtype, self.name = model, dtype, name
        self.two_body_cutoff = float(coverage_cutoff)

    def __call__(self, state):
        import torch

        if self.dtype != torch.float64:
            from torch_sim.state import SimState

            state = SimState(
                positions=state.positions.to(self.dtype),
                masses=state.masses.to(self.dtype),
                cell=state.cell.to(self.dtype),
                pbc=state.pbc,
                atomic_numbers=state.atomic_numbers,
                system_idx=state.system_idx,
            )
        out = self.model(state)
        n = int(state.cell.shape[0])
        return dict(
            energy=out["energy"].reshape(n).to(torch.float64),
            forces=out["forces"].reshape(-1, 3).to(torch.float64),
            stress=out["stress"].reshape(n, 3, 3).to(torch.float64),
        )


class PotentialEvaluator:
    """Evaluate packed systems and isolate failed predictions."""

    def __init__(self, model, device, max_batch=100, max_atoms=4096, isolate_errors=True):
        self.device, self.backend = device, "torchsim"
        self.max_batch, self.max_atoms, self.isolate_errors = max_batch, max_atoms, isolate_errors
        self.graph_metadata = dict(mode="model", enabled=False)
        self.graph_builder = None
        self.metrics = dict(
            batch_sizes=Counter(),
            calls=0,
            structures=0,
            evaluation_seconds=0.0,
            split_errors=[],
            failed_members=[],
        )
        self.model = model

    def _evaluate(self, group):
        import torch
        from ase.stress import full_3x3_to_voigt_6_stress
        from torch_sim.io import atoms_to_state

        state = atoms_to_state(group, device=torch.device(self.device), dtype=torch.float64)
        value = {k: v.detach().cpu().numpy() for k, v in self.model(state).items()}
        rows, offset = [], 0
        for index, a in enumerate(group):
            rows.append(
                dict(
                    energy=float(value["energy"][index]),
                    forces=value["forces"][offset : offset + len(a)].copy(),
                    stress=full_3x3_to_voigt_6_stress(value["stress"][index]).copy(),
                )
            )
            offset += len(a)
        return rows

    def _checked(self, group):
        start = time.perf_counter()
        self.metrics["calls"] += 1
        self.metrics["batch_sizes"][str(len(group))] += 1
        try:
            rows = self._evaluate(group)
            if len(rows) != len(group):
                raise ValueError("Potential result count mismatch")
            for a, row in zip(group, rows):
                if np.asarray(row["forces"]).shape != (len(a), 3):
                    raise ValueError("Potential force shape mismatch")
                if not all(
                    np.isfinite(np.asarray(row[k])).all() for k in ["energy", "forces", "stress"]
                ):
                    raise FloatingPointError("Nonfinite potential prediction")
                row["free_energy"] = float(row["energy"])
            self.metrics["structures"] += len(group)
            return rows
        except Exception as error:
            if not self.isolate_errors:
                raise
            message = f"{type(error).__name__}: {error}"
        finally:
            # Output tensors have reached CPU above: asynchronous GPU work is
            # included. This timer excludes any recursively retried batches.
            self.metrics["evaluation_seconds"] += time.perf_counter() - start
        if self.device.startswith("cuda:"):
            import torch

            torch.cuda.empty_cache()
        if len(group) > 1:
            self.metrics["split_errors"].append(dict(size=len(group), error=message))
            mid = len(group) // 2
            return self._checked(group[:mid]) + self._checked(group[mid:])
        self.metrics["failed_members"].append(dict(atoms=len(group[0]), error=message))
        return [dict(error=message)]

    def evaluate_many(self, atoms):
        rows = []
        for group in partition_atoms(atoms, self.max_batch, self.max_atoms):
            rows.extend(self._checked(group))
        return rows


def load_potential(weights, device="cuda:0", max_batch=100, max_atoms=4096):
    import torch
    from nequip.integrations.torchsim import NequIPTorchSimCalc

    # Compressed scale trials can exceed the default neighbor matrix capacity.
    # Size the temporary buffer without changing the model cutoff or the weights.
    options = {}
    if "SCGEN_NEQUIP_MAX_NEIGHBORS" in os.environ:
        capacity = int(os.environ["SCGEN_NEQUIP_MAX_NEIGHBORS"])
        if capacity < 1:
            raise ValueError("SCGEN_NEQUIP_MAX_NEIGHBORS must be positive")
        options["neighborlist_backend_kwargs"] = {"max_neighbors": capacity}
    model = NequIPTorchSimCalc.from_compiled_model(
        weights, device="cuda" if device.startswith("cuda") else device, **options
    )
    dtype = getattr(model, "dtype", torch.float32)
    return PotentialEvaluator(Float64Model(model, dtype, "nequip-oam-l"), device, max_batch, max_atoms)
