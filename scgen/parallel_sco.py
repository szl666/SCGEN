"""Persistent CPU SCO/FIRE actors coordinated by one batched GPU owner."""


class ParallelSCO:
    """Keep per-crystal results aligned with inputs, including empty enumerations."""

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
        feasible_starts=0,
        feasible_attempts=512,
    ):
        if not (len(structures) == len(assignments) == len(seeds)) or max_steps < 0 or fmax <= 0:
            raise ValueError("Matching inputs, nonnegative FIRE budget and positive fmax required")
        if (
            type(feasible_starts) is not int
            or feasible_starts < 0
            or type(feasible_attempts) is not int
            or feasible_attempts < 0
            or feasible_starts
            and geometry_policy != "atomic"
        ):
            raise ValueError(
                "Feasible starting pools require atomic geometry and nonnegative integer budgets"
            )
        self.specifications = {
            i: dict(structure=s, assignments=w, seed=seed, max_steps=max_steps, fmax=fmax)
            for i, (s, w, seed) in enumerate(zip(structures, assignments, seeds))
            if w
        }
        if geometry_policy != "legacy":
            for spec in self.specifications.values():
                spec.update(geometry_policy=geometry_policy, min_distance=min_distance)
        if feasible_starts:
            for spec in self.specifications.values():
                spec.update(feasible_starts=feasible_starts, feasible_attempts=feasible_attempts)
        self.results = [
            dict(index=i, seed=seed, status="running" if w else "enumeration_empty", trial_trace=[])
            for i, (w, seed) in enumerate(zip(assignments, seeds))
        ]
        self.backend, self.workers, self.pool, self.native_math = (
            backend,
            workers,
            worker_pool,
            native_math,
        )
        self._started = False
        self.functions, self.worker_metrics = {}, None
        self.timings = dict(
            setup=0.0,
            preparation=0.0,
            relaxation=0.0,
            inference=0.0,
            fire_cpu_sync=0.0,
            final_evaluation_feedback=0.0,
            callbacks=0.0,
            collect=0.0,
        )

    def _record(self, index, result):
        if "trace" in result:
            self.results[index]["trial_trace"].append(result["trace"])
        if result["kind"] == "failed":
            self.results[index].update(status="potential_failed", error=result["error"])

    def best_snapshot(self):
        return self.pool.call("best", [(i, None) for i in self.specifications])
