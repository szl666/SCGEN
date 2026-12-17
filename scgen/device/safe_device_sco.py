"""Isolate nonfinite predictions per trial and propagate model or device errors."""

from scgen.device.device_sco import DeviceParallelSCO, DeviceSCOActor

NUMERICAL_ERRORS = frozenset(
    {
        "FloatingPointError: Nonfinite potential prediction",
        "FloatingPointError: Nonfinite potential energy, forces or stress",
        "FloatingPointError: Nonfinite final trial E/F/stress",
        "FloatingPointError: Nonfinite E/F/stress in original FIRE step",
        "FloatingPointError: Nonfinite projected forces",
        "FloatingPointError: Nonfinite device FIRE state",
    }
)


class SafeDeviceSCOActor(DeviceSCOActor):
    """Original Optuna state and successful path; numerical failure is per trial."""

    def _steps(self, value):
        if type(value) is not int or not 0 <= value <= self.max_steps:
            raise ValueError(
                "Numerical failure local_steps must be an integer within the original step budget"
            )
        return value

    def _accept_relaxation(self, packet):
        if (
            isinstance(packet, dict)
            and type(packet.get("error")) is str
            and packet["error"] in NUMERICAL_ERRORS
        ):
            self._pending_numeric_steps = self._steps(packet.get("local_steps"))
            try:
                # Retains exact original actor/trial-token validation and the
                # once-only pending-token consumption before _failure dispatch.
                return super()._accept_relaxation(packet)
            finally:
                del self._pending_numeric_steps
        return super()._accept_relaxation(packet)

    def _failure(self, error):
        if type(error) is not str or error not in NUMERICAL_ERRORS or self.status != "running":
            return super()._failure(error)
        import optuna

        steps = self._steps(getattr(self, "_pending_numeric_steps", self.dynamics.nsteps))
        self._timed("Study.tell", self.study.tell, self.trial, state=optuna.trial.TrialState.FAIL)
        record = dict(
            number=self.trial.number,
            params=dict(self.trial.params),
            objective=None,
            error=error,
            state="FAIL",
            local_steps=steps,
            converged=False,
            failure_scope="trial",
            policy="explicit_nonfinite_trial_failure_continue_study",
        )
        self.trace.append(record)
        # No global error/terminal status, no finish_trial and no fabricated EFS.
        # Original ParallelSCO._record appends this trace without retiring study.
        return dict(kind="trial_failed", status=self.status, error=error, trace=record)

    def finish(self, value):
        try:
            return super().finish(value)
        except FloatingPointError as error:
            if str(error) != "Nonfinite final trial E/F/stress":
                raise
            return self._failure("FloatingPointError: " + str(error))


class SafeDeviceParallelSCO(DeviceParallelSCO):
    """Validate geometry feedback and interaction coverage settings."""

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
        require_interaction_coverage=False,
        geometry_feedback=False,
    ):
        if type(geometry_feedback) is not bool:
            raise ValueError("Geometry feedback requires an explicit boolean")
        if geometry_feedback and (geometry_policy != "atomic" or not require_interaction_coverage):
            raise ValueError("Geometry feedback requires atomic SCO with final interaction coverage")
        cutoff = None
        if require_interaction_coverage:
            import math

            try:
                cutoff = float(backend.model.two_body_cutoff)
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError("The loaded model must expose its actual interaction cutoff") from error
            if not math.isfinite(cutoff) or cutoff <= 0:
                raise ValueError("The loaded model interaction cutoff must be finite and positive")
            if geometry_policy != "atomic":
                raise ValueError("Required interaction coverage is an explicit atomic-quality policy")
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
        self.device_metrics["numerical_failure_policy"] = (
            "FAIL current trial; retain study and original total budget"
        )

        if geometry_feedback:
            from scgen.geometry_feedback import BASE_PENALTY, PENALTY_SPAN, POLICY

            for spec in self.specifications.values():
                spec["geometry_feedback"] = True
            self.device_metrics["geometry_feedback"] = dict(
                policy=POLICY,
                valid_objective_unchanged=True,
                trajectory_equivalence=False,
                penalty_lower=BASE_PENALTY,
                penalty_upper=BASE_PENALTY + PENALTY_SPAN,
                eligible_best=False,
            )
        if cutoff is not None:
            for spec in self.specifications.values():
                spec["interaction_cutoff"] = cutoff
            self.device_metrics["interaction_cutoff_A"] = cutoff
            self.device_metrics["interaction_coverage_policy"] = (
                "Reject isolated final trial atoms; periodic self-images count; no dimensionality filter"
            )
