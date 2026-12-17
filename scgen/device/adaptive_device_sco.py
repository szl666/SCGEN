"""Adaptive per-crystal trial budgets for the continuous SCO scheduler."""

import math

from scgen import ADAPTIVE_STAGES, TRIAL_CAPS

from .continuous_device_sco import ContinuousSCOActor

ACTORS = {
    "scgen.device.continuous_device_sco:ContinuousSCOActor": "scgen.device.adaptive_device_sco:AdaptiveSCOActor"
}


def budget_decision(trace, atoms, stage, cap):
    """Stop only on repeated low energies at a completed per-study barrier.

    The objective is total energy at the fixed search cell. Geometry penalties
    and repeated fixed parameters do not count as independent confirmations.
    """
    if (
        cap not in TRIAL_CAPS
        or (stage != cap and stage not in ADAPTIVE_STAGES)
        or stage > cap
        or atoms < 1
        or sorted(t["number"] for t in trace) != list(range(stage))
    ):
        raise ValueError("Budget decision requires a complete stage and valid cell")
    valid = [
        t
        for t in trace
        if t.get("objective") is not None
        and math.isfinite(t["objective"])
        and t.get("geometry_admissible", True)
        and not t.get("error")
        and t.get("state") != "FAIL"
    ]
    best = min(valid, key=lambda r: (r["objective"], r["number"]), default=None)
    near = {
        tuple(sorted(t["params"].items()))
        for t in valid
        if t["converged"] and t["objective"] - best["objective"] <= 0.005 * atoms
    }
    stable = bool(best and best["converged"] and len(near) >= 3)
    following = (
        stage if stable or stage == cap else min(cap, ADAPTIVE_STAGES[ADAPTIVE_STAGES.index(stage) + 1])
    )
    return dict(stage=stage, valid=len(valid), near=len(near), stable=stable, next=following)


class AdaptiveSCOActor(ContinuousSCOActor):
    """Process all feedback for one stage before allowing further proposals."""

    def __init__(self, spec):
        super().__init__(spec)
        self.cap = self.trial_budget
        if self.cap not in TRIAL_CAPS:
            raise ValueError("Unsupported adaptive trial cap")
        self.trial_budget = ADAPTIVE_STAGES[0]
        self.history = []
        self.cell_atoms = len(self.optimizer.structs[0])

    def dispatch(self, ops):
        packet = super().dispatch(ops)
        if self.status == "running" and self._asked == self.trial_budget and not self._inflight:
            if not self.history or self.history[-1]["stage"] < self._asked:
                decision = budget_decision(self.trace, self.cell_atoms, self._asked, self.cap)
                self.history.append(decision)
                self.trial_budget = decision["next"]
            packet["may_ask"] = self._may_ask()
            if self.trial_budget == self._asked < self.cap:
                # Retire the empty queue. The actor's actual result and trial
                # count are collected independently by the coordinator.
                packet["status"] = "budget_reached"
        return packet

    def result(self, value):
        result = super().result(value)
        result["budget_history"] = self.history
        return result
