import pytest


def test_must_have_repeated_converged_minima_per_atom():
    from scgen.device.adaptive_device_sco import budget_decision

    traces = [
        dict(number=i, objective=-40 + i * 0.002, params={"wp": i}, converged=True) for i in range(8)
    ]
    assert budget_decision(traces, 4, 8, 200)["next"] == 8
    assert (
        budget_decision(traces[:2] + [dict(r, error="x") for r in traces[2:]], 4, 8, 200)["next"] == 24
    )
    assert budget_decision([dict(r, params={"wp": 0}) for r in traces], 4, 8, 200)["next"] == 24
    assert budget_decision([dict(r, objective=None) for r in traces], 4, 8, 200)["next"] == 24
    assert budget_decision([dict(traces[0], converged=False)] + traces[1:], 4, 8, 200)["next"] == 24
    with pytest.raises(ValueError):
        budget_decision(traces[:-1], 4, 8, 200)
    assert budget_decision([dict(number=i, objective=None) for i in range(64)], 2, 64, 64)["next"] == 64


def test_adaptive_early_stop_preserves_status_and_actual_count():
    from scgen.device.adaptive_device_sco import AdaptiveSCOActor

    actor = AdaptiveSCOActor.__new__(AdaptiveSCOActor)
    actor.cap = 64
    actor._asked = actor.trial_budget = 8
    actor.cell_atoms = 4
    actor.trace = [
        dict(number=i, objective=-40 + i * 0.002, params={"wp": i}, converged=True) for i in range(8)
    ]
    actor.status = "running"
    actor._inflight = {7: {}}
    actor.history = []
    assert actor.dispatch([])["status"] == "running" and not actor.history
    actor._inflight.clear()
    for _ in range(2):
        packet = actor.dispatch([])
        assert packet["status"] == "budget_reached" and packet["asked"] == 8 and not packet["may_ask"]
    assert actor.status == "running" and len(actor.history) == 1
