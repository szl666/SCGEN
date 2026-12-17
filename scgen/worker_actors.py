"""CPU-only optimizer state owned by persistent workers; no potential model."""


class SCOActor:
    """Original WyckoffOptimizer and ASE FIRE, isolated per structure."""

    def __init__(self, spec):
        import optuna

        from .sco import WyckoffOptimizer

        self.geometry_feedback_enabled = spec.get("geometry_feedback", False)
        if type(self.geometry_feedback_enabled) is not bool:
            raise ValueError("Geometry feedback requires an explicit boolean")
        if self.geometry_feedback_enabled and spec.get("geometry_policy", "atomic") != "atomic":
            raise ValueError("Geometry feedback requires atomic SCO geometry")
        self.functions = {}
        self.optimizer = WyckoffOptimizer(
            [spec["structure"]],
            [spec["assignments"]],
            None,
            seed=spec["seed"],
            geometry_policy=spec.get("geometry_policy", "atomic"),
            min_distance=spec.get("min_distance", 0.7),
            interaction_cutoff=spec.get("interaction_cutoff"),
            require_3d_coverage=spec.get("require_3d_coverage", False),
        )
        self.study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(n_startup_trials=50, seed=spec["seed"]),
        )
        self.initial_trial = None
        if self.optimizer.geometry_policy == "atomic":
            from .initial_sco_candidate import enqueue_initial_trial

            self.initial_trial = enqueue_initial_trial(self.optimizer, self.study, 0)
        self.feasible_initialization = None
        count = spec.get("feasible_starts", 0)
        attempts = spec.get("feasible_attempts", 512)
        if type(count) is not int or count < 0 or type(attempts) is not int or attempts < 0:
            raise ValueError("Nonnegative integer feasible starting-pool budgets required")
        if count:
            from .feasible_candidates import feasible_parameter_pool

            excluded = [
                t.system_attrs["fixed_params"]
                for t in self.study.trials
                if "fixed_params" in t.system_attrs
            ]
            pool = feasible_parameter_pool(
                self.optimizer,
                seed=spec["seed"],
                count=count,
                max_attempts=attempts,
                cutoff=spec.get("interaction_cutoff"),
                exclude_params=excluded,
                require_3d=spec.get("require_3d_coverage", False),
            )
            for candidate in pool["candidates"]:
                self.study.enqueue_trial(candidate["params"])
            self.feasible_initialization = dict(
                pool["metrics"],
                counts_toward_original_trial_budget=True,
                parameters=[c["params"] for c in pool["candidates"]],
            )
        self.max_steps, self.fmax = spec["max_steps"], spec["fmax"]
        self.status, self.trace, self.error = "running", [], None
        self.trial = self.atoms = self.dynamics = self.relaxed = None
        # Per-instance timers retain the exact original method implementations.
        for name in [
            "propose_parameters",
            "build_trial_structure",
            "get_opt_params",
            "get_coordinates",
            "finish_trial",
            "calculate_penalty",
        ]:
            original = getattr(self.optimizer, name)

            def timed(*args, _fn=original, _name=name, **kwargs):
                return self._timed("WyckoffOptimizer." + _name, _fn, *args, **kwargs)

            setattr(self.optimizer, name, timed)

    def _timed(self, name, function, *args, **kwargs):
        import time

        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            row = self.functions.setdefault(name, dict(calls=0, seconds=0.0))
            row["calls"] += 1
            row["seconds"] += time.perf_counter() - start

    def _inference_atoms(self, atoms):
        # Constraints remain on the worker's atoms. The potential only consumes
        # positions/cell/species/PBC, not a repeatedly serialized Jacobian.
        result = atoms.copy()
        result.set_constraint([])
        result.calc = None
        return result

    def begin(self, _):
        import copy

        from ase.optimize import FIRE
        from pymatgen.io.ase import AseAtomsAdaptor

        self.trial = self._timed("Study.ask", self.study.ask)
        try:
            positions, constraint = self.optimizer.propose_parameters(self.trial, 0)
            candidate = self.optimizer.build_trial_structure(positions, 0)
        except Exception as error:
            feedback = self._geometry_feedback(error)
            objective = 1e6 if feedback is None else feedback["objective"]
            self.study.tell(self.trial, objective)
            record = dict(
                number=self.trial.number,
                params=dict(self.trial.params),
                objective=objective,
                local_steps=0,
                converged=False,
                error=f"{type(error).__name__}: {error}",
            )
            if feedback is not None:
                record.update(
                    geometry_feedback=feedback,
                    geometry_admissible=False,
                    state="COMPLETE",
                    failure_phase="construction",
                )
            self.trace.append(record)
            return dict(kind="penalized", trace=record)
        self.atoms = AseAtomsAdaptor.get_atoms(candidate)
        if constraint is not None:
            owned_constraint = copy.deepcopy(constraint)
            self.atoms.set_constraint(owned_constraint)
        self.dynamics = FIRE(self.atoms, logfile=None)
        self.dynamics.fmax, self.dynamics.max_steps = self.fmax, self.max_steps
        return dict(kind="active", atoms=self._inference_atoms(self.atoms))

    def _geometry_feedback(self, error):
        if not self.geometry_feedback_enabled:
            return None
        from .geometry_feedback import feedback_for

        return self._timed("geometry_feedback", feedback_for, error)

    def _failure(self, error):
        import optuna

        self.study.tell(self.trial, state=optuna.trial.TrialState.FAIL)
        self.status, self.error = "potential_failed", error
        record = dict(
            number=self.trial.number,
            params=dict(self.trial.params),
            objective=None,
            error=error,
            state="FAIL",
        )
        self.trace.append(record)
        return dict(kind="failed", status=self.status, error=error, trace=record)

    def finish(self, value):
        import numpy as np

        from .crystal_geometry import InvalidCrystalGeometry

        if "error" in value:
            return self._failure(value["error"])
        if not all(np.isfinite(np.asarray(value[k])).all() for k in ["energy", "forces", "stress"]):
            raise FloatingPointError("Nonfinite final trial E/F/stress")
        fallback_before = self.optimizer.fallback_energies.get(0)
        try:
            objective = self.optimizer.finish_trial(
                self.relaxed, 0, energy_forces=(float(value["energy"]), np.asarray(value["forces"]))
            )
        except InvalidCrystalGeometry as error:
            import optuna

            if self.optimizer.fallback_energies.get(0) != fallback_before:
                self._keep_fallback_constraint()
            feedback = self._geometry_feedback(error)
            if feedback is None:
                self._timed(
                    "Study.tell", self.study.tell, self.trial, state=optuna.trial.TrialState.FAIL
                )
            else:
                self._timed("Study.tell", self.study.tell, self.trial, feedback["objective"])
            record = dict(
                number=self.trial.number,
                params=dict(self.trial.params),
                objective=None if feedback is None else feedback["objective"],
                local_steps=self.dynamics.nsteps,
                converged=False,
                state="FAIL" if feedback is None else "COMPLETE",
                failure_scope="trial",
                error=f"{type(error).__name__}: {error}",
                geometry_admissible=False,
            )
            if feedback is not None:
                record["geometry_feedback"] = feedback
                record["failure_phase"] = "post_relaxation"
            self.trace.append(record)
            return dict(kind="trial_failed", trace=record)
        self._timed("Study.tell", self.study.tell, self.trial, objective)
        record = dict(
            number=self.trial.number,
            params=dict(self.trial.params),
            objective=float(objective),
            local_steps=self.dynamics.nsteps,
            converged=self.converged,
        )
        self.trace.append(record)
        return dict(kind="finished", trace=record)

    def best(self, _):
        found = self.optimizer.best_or_fallback(0)
        if found is None:
            return {}
        structure, objective, fallback = found
        best = dict(structure=structure, best_objective=objective)
        if fallback:
            best["dimensionality_fallback"] = True
            if hasattr(self, "_fallback_constraint"):
                # The frozen IncumbentDeviceSCOActor.best attaches _best_constraint to what
                # this returns; no 3D trial exists yet, so it is the fallback's constraint.
                # A later 3D incumbent overwrites both in IncumbentDeviceSCOActor.finish.
                self._best_constraint = self._fallback_constraint
                self._best_constraint_trial = self._fallback_constraint_trial
        return best

    def _keep_fallback_constraint(self):
        """Snapshot the affine constraint of a new non-3D fallback (device actors only).

        Same checks as the frozen incumbent snapshot: the saved structure must be
        the actor's current geometry and satisfy the constraint.
        """
        if not hasattr(self, "_constraint"):
            return
        import copy

        import numpy as np
        from pymatgen.io.ase import AseAtomsAdaptor

        from .periodic_constraints import periodic_constraint_residual

        saved = AseAtomsAdaptor.get_atoms(self.optimizer.fallback_structures[0])
        if (
            not np.array_equal(saved.numbers, self.atoms.numbers)
            or not np.allclose(saved.cell, self.atoms.cell, rtol=0, atol=1e-11)
            or not np.allclose(saved.positions, self.atoms.positions, rtol=0, atol=1e-10)
        ):
            raise ValueError("Fallback constraint snapshot geometry differs from saved fallback")
        constraint = self._constraint()
        if periodic_constraint_residual(self.atoms, constraint) >= 1e-8:
            raise ValueError("Fallback affine constraint residual exceeds original tolerance")
        self._fallback_constraint = copy.deepcopy(constraint.todict())
        self._fallback_constraint_trial = self.trial.number

    def result(self, _):
        result = dict(status=self.status, trial_trace=self.trace, functions=self.functions)
        if self.feasible_initialization is not None:
            result["feasible_initialization"] = dict(self.feasible_initialization)
        if self.geometry_feedback_enabled:
            from .geometry_feedback import POLICY

            result["geometry_feedback"] = dict(
                policy=POLICY,
                valid_objective_unchanged=True,
                invalid_feedback_count=sum("geometry_feedback" in t for t in self.trace),
            )
        if self.initial_trial is not None:
            result["initial_trial"] = dict(self.initial_trial)
        if self.error:
            result["error"] = self.error
        if self.status == "running":
            best = self.best(None)
            result.update(status="completed" if best else "sco_failed", **best)
            alternative = self.optimizer.lower_non3d_alternative(0)
            if alternative is not None:
                result["dimensionality_alternative"] = alternative
        return result
