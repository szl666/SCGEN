"""Contracts for the published pipeline. No weights or GPU required by default."""

import os
from pathlib import Path

import pytest
import torch


def test_budgets_are_independent():
    from scgen.cli import parser
    from scgen.device.adaptive_device_sco import ADAPTIVE_STAGES, budget_decision

    args = parser().parse_args(["--model", "model.pt", "--checkpoint", "nequip.pt2", "-o", "out"])
    assert args.trials == 256 and args.relax_steps == 200
    assert ADAPTIVE_STAGES[-1] == 256
    trace = [dict(number=i, objective=None) for i in range(256)]
    assert budget_decision(trace[:128], 1, 128, 256)["next"] == 256
    assert budget_decision(trace, 1, 256, 256)["next"] == 256
    assert budget_decision(trace[:128], 1, 128, 200)["next"] == 200


def test_crystal_information_only():
    from scgen.civae import CIVAE

    torch.manual_seed(11)
    model = CIVAE().eval()
    with pytest.raises(ValueError):
        model.decode(torch.zeros(3, 255))
    with pytest.raises(ValueError):
        model.decode(torch.full((1, 256), float("nan")))
    rows = model.decode(torch.randn(2, 256))
    # A potential can change the global default dtype during initialization.
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        assert len(model.decode(torch.zeros(1, 256))) == 1
    finally:
        torch.set_default_dtype(default)
    assert len(rows) == 2
    for row in rows:
        assert set(row) == {
            "spacegroup",
            "atom_types",
            "atom_counts",
            "angles",
            "lengths",
            "class_id",
            "valid",
        }
        assert len(row["lengths"]) == len(row["angles"]) == 3


def test_real_checkpoint_if_supplied():
    from scgen.civae import CIVAE

    path = os.environ.get("SCGEN_TEST_MODEL")
    if not path:
        pytest.skip("set SCGEN_TEST_MODEL to a local checkpoint")
    m = CIVAE.from_checkpoint(Path(path))
    z = torch.randn((12, 256), generator=torch.Generator().manual_seed(20401000))
    rows = m.decode(z)
    assert rows == m.decode(z)
    assert any(x["valid"] for x in rows)
