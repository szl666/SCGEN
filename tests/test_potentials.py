"""Exercise adapter selection and packing without importing optional runtimes."""

import json
from types import SimpleNamespace

import pytest
import torch
from ase.build import bulk

from scgen.cli import _prepare, parser
from scgen.device.adapters import DEFAULT_POTENTIAL, POTENTIALS
from scgen.device.potentials import load_potential


def test_registry_help_and_resume(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        parser().parse_args(["--list-potentials"])
    assert e.value.code == 0
    output = capsys.readouterr().out
    assert all(name in output for name in POTENTIALS)
    weights = tmp_path / "weights"
    weights.write_bytes(b"test")
    args = parser().parse_args(
        ["--model", str(weights), "--checkpoint", str(weights), "-o", str(tmp_path / "out")]
    )
    _prepare(args)
    path = args.output / "run.json"
    meta = json.loads(path.read_text())
    assert meta.pop("potential") == DEFAULT_POTENTIAL
    path.write_text(json.dumps(meta))
    _prepare(args)
    args.potential = next(k for k in POTENTIALS if k != DEFAULT_POTENTIAL)
    with pytest.raises(ValueError):
        _prepare(args)
    args.checkpoint = None
    with pytest.raises(ValueError, match="checkpoint"):
        _prepare(args)
    args.output = tmp_path / "packaged"
    args.potential = next(k for k, v in POTENTIALS.items() if v.default_model)
    _prepare(args)
    assert (
        json.loads((args.output / "run.json").read_text())["potential_model"]
        == POTENTIALS[args.potential].default_model
    )


@pytest.mark.parametrize("name", POTENTIALS)
def test_adapter_routing_and_packed_output(monkeypatch, name):
    def fake(state):
        assert state.positions.dtype == torch.float32
        n = len(state.cell)
        return dict(
            energy=torch.arange(n, dtype=torch.float32),
            forces=state.positions,
            stress=torch.eye(3).repeat(n, 1, 1),
        )

    fake.z_table = SimpleNamespace(zs=[6, 29])

    def load(weights, device):
        assert (weights, device) == ("file", "cpu")
        return fake, torch.float32

    monkeypatch.setitem(POTENTIALS, name, POTENTIALS[name]._replace(build=load))
    backend = load_potential("file", device="cpu", name=name)
    backend.isolate_errors = False
    frames = [bulk("Cu", "fcc", a=3.65), bulk("C", "diamond", a=3.55)]
    rows = backend.evaluate_many(frames)
    assert [r["energy"] for r in rows] == [0.0, 1.0]
    for r, atoms in zip(rows, frames, strict=True):
        assert r["forces"].shape == (len(atoms), 3)
        assert r["stress"].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
