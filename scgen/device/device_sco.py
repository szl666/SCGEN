"""Validate trial identities, affine constraints and per-trial GPU results."""

import math

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixScaledParametricRelations
from pymatgen.io.ase import AseAtomsAdaptor

from scgen.parallel_sco import ParallelSCO
from scgen.worker_actors import SCOActor


class DeviceSCOActor(SCOActor):
    """Original study plus a validated, once-only local-relaxation state import."""

    def __init__(self, spec):
        if type(spec.get("device_index")) is not int:
            raise ValueError("Device actor requires its original integer engine index")
        super().__init__(spec)
        self.device_index = spec["device_index"]
        self._pending_device_trial = None

    def _constraint(self):
        constraints = self.atoms.constraints
        if (
            len(constraints) != 1
            or type(constraints[0]) is not FixScaledParametricRelations
            or not np.array_equal(constraints[0].indices, np.arange(len(self.atoms)))
            or constraints[0].Jacobian.shape[0] != 3 * len(self.atoms)
        ):
            raise ValueError(
                "Device relaxation requires one original full-system scaled parametric constraint"
            )
        return constraints[0]

    def begin(self, value):
        result = super().begin(value)
        self._pending_device_trial = None
        if result["kind"] == "active":
            self._constraint()
            self._pending_device_trial = self.trial.number
            result.update(relaxation_atoms=self.atoms.copy(), trial_number=self.trial.number)
        return result

    def accept_relaxation(self, packet):
        return self._timed("DeviceSCOActor.accept_relaxation", self._accept_relaxation, packet)

    def _accept_relaxation(self, packet):
        if (
            not isinstance(packet, dict)
            or self._pending_device_trial is None
            or type(packet.get("trial_number")) is not int
            or packet["trial_number"] != self._pending_device_trial
            or self.trial.number != self._pending_device_trial
        ):
            raise ValueError("Foreign, missing or already accepted device trial token")
        if type(packet.get("id")) is not int or packet["id"] != self.device_index:
            raise ValueError("Device packet actor identity mismatch")
        if "error" in packet:
            if not isinstance(packet["error"], str):
                raise ValueError("Device error packet requires the original string error")
            self._pending_device_trial = None
            return self._failure(packet["error"])
        constraint = self._constraint()
        n = len(self.atoms)

        def array(name, shape):
            value = packet.get(name)
            if (
                not isinstance(value, np.ndarray)
                or value.dtype != np.dtype("float64")
                or value.shape != shape
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Invalid finite float64 device {name} shape")
            return value.copy()

        positions = array("positions", (n, 3))
        shift = array("const_shift", constraint.const_shift.shape)
        steps, count = packet.get("local_steps"), packet.get("Nsteps")
        if (
            type(steps) is not int
            or not 0 <= steps <= self.max_steps
            or type(count) is not int
            or not 0 <= count <= steps
        ):
            raise ValueError("Invalid device FIRE step counters")
        converged = packet.get("converged")
        if type(converged) is not bool or (not converged and steps != self.max_steps):
            raise ValueError("Device termination must be original convergence or step cap")
        velocity = None if packet.get("velocity") is None else array("velocity", (3 * n,))
        if (steps == 0) != (velocity is None):
            raise ValueError("Device velocity must match original FIRE initialization state")
        dt, alpha = packet.get("dt"), packet.get("a")
        if (
            type(dt) is not float
            or not math.isfinite(dt)
            or not 0 < dt <= self.dynamics.dtmax
            or type(alpha) is not float
            or not math.isfinite(alpha)
            or not 0 <= alpha <= self.dynamics.astart
        ):
            raise ValueError("Invalid device FIRE dt or a")
        evaluation = packet.get("last_evaluation")
        if not isinstance(evaluation, dict) or any(
            key not in evaluation for key in ("energy", "forces", "stress")
        ):
            raise ValueError(
                "Last local potential evaluation is required for original Atoms/Structure state"
            )
        if (
            not all(
                np.isfinite(np.asarray(evaluation[key])).all() for key in ("energy", "forces", "stress")
            )
            or np.asarray(evaluation["energy"]).size != 1
            or np.asarray(evaluation["forces"]).shape != (n, 3)
            or np.asarray(evaluation["stress"]).shape != (6,)
        ):
            raise ValueError("Invalid last local potential E/F/stress")
        evaluation = {
            key: np.asarray(evaluation[key]).copy()
            for key in ("energy", "free_energy", "forces", "stress")
            if key in evaluation
        }
        # Validate everything first. No set_positions: that would project twice.
        self.atoms.arrays["positions"] = positions
        constraint.const_shift = shift
        dyn = self.dynamics
        dyn.vel, dyn.dt, dyn.a, dyn.Nsteps, dyn.nsteps = velocity, dt, alpha, count, steps
        self.converged = converged
        self.atoms.calc = SinglePointCalculator(self.atoms, **evaluation)
        self._pending_device_trial = None
        self.relaxed = AseAtomsAdaptor.get_structure(self.atoms)
        return dict(kind="ready", atoms=self._inference_atoms(AseAtomsAdaptor.get_atoms(self.relaxed)))


class DeviceParallelSCO(ParallelSCO):
    """One-shot original study coordinator, with only local relaxation replaced."""

    def __init__(
        self,
        structures,
        assignments,
        backend,
        seeds,
        max_steps=200,
        fmax=0.01,
        *,
        workers=4,
        worker_pool=None,
        native_math=False,
        geometry_policy="atomic",
        min_distance=0.7,
    ):
        if (
            getattr(backend, "backend", None) != "torchsim"
            or getattr(backend, "devices", None) is not None
            or not isinstance(getattr(backend, "device", None), str)
        ):
            raise ValueError("Device SCO requires an explicit single-device torchsim backend")
        super().__init__(
            structures,
            assignments,
            backend,
            seeds,
            max_steps,
            fmax,
            workers=workers,
            worker_pool=worker_pool,
            native_math=native_math,
            geometry_policy=geometry_policy,
            min_distance=min_distance,
        )
        self.device_max_steps, self.device_fmax = max_steps, fmax
        self.device_metrics = dict(
            round_count=0,
            evaluation_seconds=0.0,
            state_feedback_seconds=0.0,
            rounds=[],
            fire_cpu_sync_note="replaced_by_device_advance; no CPU FIRE steps timed",
            advance_seconds_note="Driver advance_seconds measures host dispatch, not GPU kernel elapsed time",
        )
