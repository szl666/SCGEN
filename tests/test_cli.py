import json
from hashlib import sha256

import numpy as np
import pytest

from scgen.cli import _batch_file, _devices, _prepare, _read_batch, parser, run


def options(tmp_path, *extra):
    model = tmp_path / "model"
    potential = tmp_path / "potential"
    model.write_bytes(b"model")
    potential.write_bytes(b"potential")
    return parser().parse_args(
        ["--model", str(model), "--checkpoint", str(potential), "-o", str(tmp_path / "out"), *extra]
    )


def test_restart_checks_identity_and_input(tmp_path):
    args = options(tmp_path, "-n", "3", "--seed", "10")
    assert _prepare(args) == 3
    assert _prepare(args) == 3
    args.trials = 64
    with pytest.raises(ValueError):
        _prepare(args)
    args.trials = 256
    args.model.write_bytes(b"changed")
    with pytest.raises(ValueError):
        _prepare(args)


def test_restart_verifies_output_and_does_not_repeat_completed_batches(tmp_path):
    args = options(tmp_path, "-n", "2")
    _prepare(args)
    path = args.output / "structures" / "00000001.cif"
    path.write_bytes(b"sample")
    rows = [
        dict(id=0, status="invalid_ci"),
        dict(id=1, status="accepted", file=path.name, sha256=sha256(path.read_bytes()).hexdigest()),
    ]
    _batch_file(args, 0).write_text(json.dumps(rows))
    run(args)
    assert json.loads((args.output / "results.json").read_text()) == rows
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        run(args)
    _batch_file(args, 0).write_text(json.dumps(rows[::-1]))
    with pytest.raises(ValueError):
        _read_batch(args, 0, 2)


def test_custom_latents(tmp_path):
    path = tmp_path / "z.npy"
    args = options(tmp_path, "--latents", str(path))
    for value in (np.ones((2, 255)), np.full((2, 256), np.nan), np.ones((0, 256))):
        np.save(path, value)
        with pytest.raises(ValueError):
            _prepare(args)
    z = np.arange(512, dtype=np.float32).reshape(2, 256)
    np.save(path, z)
    assert _prepare(args) == 2
    np.testing.assert_array_equal(np.load(args.output / "latents.npy"), z)


def test_gpu_indices_respect_device_mask(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    assert _devices("1,0") == ["5", "3"]
    for spec in ("1,1", "2", "-1", ""):
        with pytest.raises(ValueError):
            _devices(spec)


def test_idle_gpus_claim_pending_batches_once():
    import multiprocessing as mp

    from scgen.cli import _claim_batches

    pending = [0, 125, 375, 500, 625, 750]
    cursor = mp.get_context("spawn").Value("q", 0)
    first = _claim_batches(pending, cursor)
    second = _claim_batches(pending, cursor)
    assert next(first) == 0
    assert next(second) == 125
    assert list(first) == pending[2:]
    assert not list(second)
