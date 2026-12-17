"""Command line and restartable multi-GPU generation."""

import argparse
import json
import os
import sys
import tempfile
import time
from hashlib import sha256
from pathlib import Path

from . import TRIAL_CAPS
from .device.adapters import DEFAULT_POTENTIAL, POTENTIALS


def parser():
    p = argparse.ArgumentParser(
        prog="scgen generate",
        formatter_class=argparse.RawTextHelpFormatter,
        description="Generate crystals with CIVAE and SCO.",
    )
    p.add_argument("--model", type=Path, required=True, help="CIVAE model.pt")
    p.add_argument(
        "--potential",
        choices=sorted(POTENTIALS),
        default=DEFAULT_POTENTIAL,
        help="Potential adapter (default %(default)s)",
    )
    p.add_argument(
        "--list-potentials",
        action="version",
        version="\n".join(
            f"{k:<21} {v.runtime}   {v.default_model or 'checkpoint file'}"
            for k, v in POTENTIALS.items()
        ),
        help="List adapters, runtime packages and checkpoint types",
    )
    p.add_argument("--checkpoint", type=Path, help="Potential checkpoint or runtime model identifier")
    p.add_argument("-o", "--output", type=Path, required=True)
    sources = p.add_mutually_exclusive_group()
    sources.add_argument("-n", "--samples", type=int, help="Number of latent draws (default 100)")
    sources.add_argument("--latents", type=Path, help="N by 256 .npy array")
    p.add_argument("--flow-prior", type=Path, help="Map Gaussian draws through a trained flow.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--trials",
        type=int,
        choices=TRIAL_CAPS,
        default=TRIAL_CAPS[-1],
        help="SCO search cap per crystal (default %(default)s)",
    )
    p.add_argument(
        "--relax-steps", type=int, default=200, help="FIRE steps per relaxation (default 200)"
    )
    p.add_argument("--devices", default="0", help="Comma-separated GPU indices within visible devices")
    p.add_argument("--workers", type=int, default=8, help="CPU workers per GPU")
    p.add_argument("--batch-size", type=int, default=125, help="Latents per restartable batch")
    return p


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _latents(args, *, saved=None):
    import numpy as np

    if args.latents:
        if args.flow_prior:
            raise ValueError("Use --flow-prior for sampled vectors or --latents for precomputed vectors")
        z = np.load(args.latents, allow_pickle=False)
        if z.dtype.kind not in "fiu":
            raise ValueError("Latents must be real numbers")
        z = np.ascontiguousarray(z, dtype=np.float32)
    else:
        import torch

        n = 100 if args.samples is None else args.samples
        if n <= 0:
            raise ValueError("Expected a positive sample count")
        if args.flow_prior and saved is not None:
            z = np.load(saved, allow_pickle=False)
            if z.shape != (n, 256) or z.dtype != np.float32:
                raise ValueError("Saved flow samples have changed")
        else:
            draws = torch.randn(n, 256, generator=torch.Generator().manual_seed(args.seed))
            if args.flow_prior:
                from .civae.prior import load_prior

                flow = load_prior(args.flow_prior, "cpu")
                draws = torch.cat([flow(chunk) for chunk in draws.split(1024)])
            z = draws.numpy()
    if z.ndim != 2 or not len(z) or z.shape[1] != 256 or not np.isfinite(z).all():
        raise ValueError("Expected finite latents with shape [N, 256]")
    return z


def _prepare(args):
    import numpy as np

    from .quality import write_json

    if not 0 <= args.seed < 2**32 or min(args.relax_steps, args.workers, args.batch_size) < 1:
        raise ValueError(
            "Use a nonnegative 32-bit seed and positive workers, batch size and relaxation steps"
        )
    dest = args.output
    config = dest / "run.json"
    path = dest / "latents.npy"
    z = _latents(args, saved=path if config.exists() else None)
    if args.seed + len(z) > 2**32:
        raise ValueError("Seed range exceeds 32 bits")
    spec = POTENTIALS[args.potential]
    if spec.default_model is None:
        if args.checkpoint is None or not args.checkpoint.is_file():
            raise ValueError("This potential requires a local --checkpoint file")
        identity = dict(potential_sha256=_digest(args.checkpoint))
    else:
        identity = dict(potential_model=str(args.checkpoint or spec.default_model))
    data = dict(
        potential=args.potential,
        **identity,
        samples=len(z),
        seed=args.seed,
        trials=args.trials,
        relax_steps=args.relax_steps,
        batch_size=args.batch_size,
        model_sha256=_digest(args.model),
        latent_sha256=sha256(z.tobytes()).hexdigest(),
    )
    if args.flow_prior:
        data["flow_sha256"] = _digest(args.flow_prior)
    dest.mkdir(parents=True, exist_ok=True)
    if config.exists():
        previous = json.loads(config.read_text())
        # Older manifests predate adapter selection and always used the default.
        previous.setdefault("potential", DEFAULT_POTENTIAL)
        if previous != data or not np.array_equal(np.load(path, allow_pickle=False), z):
            raise ValueError("Output directory belongs to another run or has altered latents")
    else:
        if any(dest.iterdir()):
            raise ValueError("Choose an empty directory or resume an existing SCGEN run")
        np.save(path, z)
        write_json(config, data)
    for folder in ["batches", "structures"]:
        (dest / folder).mkdir(exist_ok=True)
    return len(z)


def _batch_file(args, start):
    return args.output / "batches" / f"{start:08d}.json"


def _read_batch(args, start, count):
    rows = json.loads(_batch_file(args, start).read_text())
    if [r["id"] for r in rows] != list(range(start, min(start + args.batch_size, count))):
        raise ValueError(f"Incomplete batch at {start}")
    for r in rows:
        if r["status"] == "accepted":
            filename = f"{r['id']:08d}.cif"
            if r["file"] != filename or _digest(args.output / "structures" / filename) != r["sha256"]:
                raise ValueError(f"Modified CIF for latent {r['id']}")
    return rows


def _claim_batches(pending, cursor):
    """Let the next free GPU claim a batch. A process crash leaves that batch unsealed."""
    while True:
        with cursor.get_lock():
            if cursor.value >= len(pending):
                return
            start = pending[cursor.value]
            cursor.value += 1
        yield start


def _worker(args, device, pending, cursor):
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    os.environ.setdefault("SCGEN_POOL_PREFILTER", "1")
    import numpy as np
    import optuna
    import torch

    from .civae import CIVAE
    from .device.adaptive_device_sco import ACTORS
    from .device.potentials import load_potential
    from .parallel_workers import ActorPool
    from .quality import write_json
    from .search import generate_batch

    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if not torch.cuda.is_available():
        raise RuntimeError(f"GPU {device} is unavailable")
    z = np.load(args.output / "latents.npy", allow_pickle=False)
    model = CIVAE.from_checkpoint(args.model, device="cuda:0")
    backend = load_potential(
        args.checkpoint or POTENTIALS[args.potential].default_model, name=args.potential
    )
    with (
        torch.autograd.set_multithreading_enabled(False),
        ActorPool(args.workers, native_math=True, actor_overrides=ACTORS) as pool,
    ):
        for start in _claim_batches(pending, cursor):
            t = time.monotonic()
            batch = z[start : start + args.batch_size]
            with tempfile.TemporaryDirectory(dir=args.output) as folder:
                rows = generate_batch(batch, start, args, model, backend, pool, Path(folder))
                for row in rows:
                    if row["status"] == "accepted":
                        name = row["file"]
                        (Path(folder) / name).replace(args.output / "structures" / name)
            write_json(_batch_file(args, start), rows, compact=True)
            kept = sum(r["status"] == "accepted" for r in rows)
            print(
                f"GPU {device} | inputs {start}–{start + len(rows) - 1} | {kept}/{len(rows)} CIFs | {time.monotonic() - t:.1f} s",
                flush=True,
            )


def _devices(spec):
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    mapping = visible.split(",") if visible is not None else None
    devices = []
    for token in spec.split(","):
        if not token.isdecimal() or (mapping is not None and int(token) >= len(mapping)):
            raise ValueError(f"Expected a visible GPU index, got {token!r}")
        value = mapping[int(token)].strip() if mapping is not None else str(int(token))
        if not value or value == "-1" or value in devices:
            raise ValueError("Expected distinct visible CUDA devices")
        devices.append(value)
    return devices


def run(args):
    import multiprocessing as mp

    from .quality import write_json

    devices = _devices(args.devices)
    count = _prepare(args)
    starts = range(0, count, args.batch_size)
    pending = []
    for start in starts:
        if _batch_file(args, start).exists():
            _read_batch(args, start, count)
        else:
            pending.append(start)
    if pending:
        ctx = mp.get_context("spawn")
        cursor = ctx.Value("q", 0)
        jobs = [
            ctx.Process(target=_worker, args=(args, device, pending, cursor))
            for device in devices[: len(pending)]
        ]
        for job in jobs:
            job.start()
        for job in jobs:
            job.join()
        if any(job.exitcode for job in jobs):
            raise RuntimeError(
                "Generation interrupted. Rerun the same command to retry unfinished batches."
            )
    rows = [r for start in starts for r in _read_batch(args, start, count)]
    write_json(args.output / "results.json", rows, compact=True)
    accepted = sum(r["status"] == "accepted" for r in rows)
    print(f"{accepted} CIFs from {count} latent vectors in {args.output}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv in ([], ["--help"], ["-h"]):
        print(
            "Usage: scgen {prepare,train,generate} [options]\n\n"
            "  prepare    Build graph shards and conventional-cell targets from CIFs\n"
            "  train      Train CIVAE and fit the latent prior\n"
            "  generate   Decode latents and run SCO\n\n"
            "Use scgen COMMAND --help for details."
        )
        return
    if argv and argv[0] == "generate":
        argv.pop(0)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    if argv and argv[0] in ("prepare", "train"):
        if argv[0] == "prepare":
            from .civae.data import main as command
        else:
            from .civae.train import main as command
        return command(argv[1:])
    args = parser().parse_args(argv)
    run(args)
