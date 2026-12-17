"""CPU checks for the complete CIF to trainable CIVAE path."""

import json

import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.io import write

from scgen.civae import CIVAE
from scgen.civae.data import batch, load
from scgen.civae.objectives import risk
from scgen.civae.train import LOSS_WEIGHTS, checkpoint, slices, statistics
from scgen.cli import main


def test_distributed_tail_weights():
    for n in [1, 4, 6, 7, 11, 17, 25]:
        ranks = [list(slices(n, 2, r, 6)) for r in range(6)]
        covered = []
        for step in zip(*ranks, strict=True):
            assert sum(w for _, _, w in step) == pytest.approx(6.0)
            for lo, hi, w in step:
                assert 0 <= lo < hi <= n and hi - lo <= 2
                if w > 0:
                    covered.extend(range(lo, hi))
        assert covered == list(range(n))


def test_exact_failure_prefers_valid_branches():
    logits = torch.zeros(2, 3, requires_grad=True)
    good = torch.tensor([[True, False, False], [False, True, False]])
    loss = risk(logits, good)
    assert loss.item() == pytest.approx(2.0 / 3.0)
    loss.backward()
    assert (logits.grad[good] < 0).all() and (logits.grad[~good] > 0).all()


def test_prepare_encode_loss_and_export(tmp_path):
    from scgen.civae.cgtnet import CGTEncoder

    train, val, data = (tmp_path / name for name in ("train", "val", "data"))
    train.mkdir()
    val.mkdir()
    write(train / "a.cif", bulk("Cu", "fcc", a=3.6))
    write(train / "b.cif", bulk("NaCl", "rocksalt", a=5.63))
    write(val / "c.cif", bulk("Al", "fcc", a=4.05))
    (train / "bad.cif").write_text("invalid cif")
    argv = ["prepare", "--train", str(train), "--validation", str(val), "-o", str(data)]
    main(argv)
    main(argv)
    ds = json.loads((data / "manifest.json").read_text())
    entry = ds["train"][0]
    assert entry["n"] == 2 and entry["rejected"] == 1
    db = load(data, entry)
    b = batch(db, 0, 2, "cpu")
    assert b.sg.tolist() == [224, 224]
    assert sorted(b.num_atoms_conv.tolist()) == [4, 8]
    assert b.edge_index.shape[1] <= 16 * len(b.atom_types)
    stats, refs = statistics(data, ds["train"])
    assert refs[1][224] == 1.0
    model = CIVAE(stats, encoder=CGTEncoder())
    loss, metrics = model.loss(b, 0.02, LOSS_WEIGHTS, physics=True)
    assert torch.isfinite(loss) and metrics["mask_violations"] == 0
    assert metrics["charge"] > 0 and metrics["wyckoff"] > 0
    loss.backward()
    assert torch.isfinite(model.encoder.proj[-1].weight.grad).all()
    assert model.encoder.proj[-1].weight.grad.abs().sum() > 0
    dest = tmp_path / "model.pt"
    torch.save(checkpoint(model), dest)
    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(b)
        assert mu.shape == (2, 256)
        restored = CIVAE.from_checkpoint(dest, with_encoder=True)
        torch.testing.assert_close(restored.encode(b)[0], mu)
        decoder = CIVAE.from_checkpoint(dest)
        assert decoder.encoder is None
        assert decoder.decode(mu) == model.decode(mu)
    (val / "copy.cif").write_bytes((train / "a.cif").read_bytes())
    with pytest.raises(ValueError, match="identical"):
        main(argv)
    (data / entry["file"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Corrupt"):
        load(data, entry)


def test_flow_sample_restart(tmp_path, monkeypatch):
    from scgen.civae import prior
    from scgen.cli import _prepare, parser

    model, weights, flow = [tmp_path / k for k in ("model", "weights", "flow")]
    for path in (model, weights, flow):
        path.write_bytes(b"test")
    args = parser().parse_args(
        [
            "--model",
            str(model),
            "--checkpoint",
            str(weights),
            "--flow-prior",
            str(flow),
            "-n",
            "2",
            "-o",
            str(tmp_path / "out"),
        ]
    )
    monkeypatch.setattr(prior, "load_prior", lambda *args: lambda z: z + 1.0)
    _prepare(args)
    draws = torch.randn(2, 256, generator=torch.Generator().manual_seed(0))
    np.testing.assert_array_equal(np.load(args.output / "latents.npy"), (draws + 1.0).numpy())
    monkeypatch.setattr(prior, "load_prior", lambda *args: pytest.fail("completed flow reran"))
    assert _prepare(args) == 2
    flow.write_bytes(b"changed")
    with pytest.raises(ValueError):
        _prepare(args)
    args.latents = args.output / "latents.npy"
    with pytest.raises(ValueError, match="precomputed"):
        _prepare(args)
