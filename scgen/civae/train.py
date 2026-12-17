"""Sharded CIVAE training, distributed graph encoding and decoder refinement."""

import argparse
import copy
import json
import math
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from ..quality import write_json
from .data import batch, digest, load, save
from .model import CIVAE, FREE, SYSTEM_OF_SG, lattice_targets
from .objectives import latent

LOSS_WEIGHTS = dict(lattice_nll=2.0, type=5.0, count=5.0, sp=5.0, cls=1.0, nel=1.0)


def statistics(data, entries):
    """Fit normalization on free crystal-system dimensions of the training set."""
    from types import SimpleNamespace

    moments = torch.zeros((3, 6), dtype=torch.float64)
    freq = torch.zeros(7, 3)
    sg = torch.zeros(230)
    count = torch.zeros(7)
    for row in entries:
        d = SimpleNamespace(**load(data, row))
        x = lattice_targets(d).double()
        mask = FREE[d.system].double()
        moments += torch.stack([mask.sum(0), (x * mask).sum(0), (x.square() * mask).sum(0)])
        freq += torch.bincount(3 * d.system + d.vcls, minlength=21).view(7, 3)
        sg += torch.bincount(d.sg, minlength=230)
        count += torch.bincount((d.species > 0).sum(1) - 1, minlength=7)
    n, s, q = moments
    mean = s / n.clamp_min(1)
    std = (q / n.clamp_min(1) - mean.square()).clamp_min(0).sqrt()
    mean[3:][n[3:] == 0] = 90.0
    std[std < 1.0e-5] = 1.0
    freq += 0.5
    return (mean.float(), std.float()), (
        freq / freq.sum(1, keepdim=True),
        sg / sg.sum(),
        count / count.sum(),
    )


def slices(n, size, rank=0, world=1):
    """Every rank runs the same number of backward calls, including short tails."""
    steps = math.ceil(n / (world * size))
    total = steps * world
    for j in range(rank, total, world):
        lo, hi = n * j // total, n * (j + 1) // total
        # A rank with no examples contributes zero, keeping synchronized gradients.
        yield (
            lo,
            hi if hi > lo else lo + 1,
            (hi - lo) * world / (n * (j // world + 1) // steps - n * (j // world) // steps),
        )


class Objective(nn.Module):
    def __init__(self, model, stage, refs, device):
        super().__init__()
        self.net = model
        self.stage = stage
        self.refs = refs
        self.systems = torch.as_tensor(SYSTEM_OF_SG, device=device)

    def forward(self, b, beta):
        loss, _ = self.net.loss(b, beta, LOSS_WEIGHTS, physics=self.stage != "backbone")
        if self.stage in ("class", "distribution"):
            z = torch.randn(256, 256, device=loss.device)
            extra = latent(self.net, z, self.refs, self.systems, self.stage == "distribution")
            loss = loss + 0.1 * extra["prior"] + 0.25 * extra.get("coverage", 0.0)
        return loss


@torch.no_grad()
def validate(model, data, entries, size, device):
    from pymatgen.core import Lattice

    model.eval()
    total = correct = valid = 0
    for entry in entries:
        db = load(data, entry)
        for lo, hi, _ in slices(entry["n"], size):
            b = batch(db, lo, hi, device)
            mu, _ = model.encode(b)
            for i, row in enumerate(model.decode(mu), lo):
                total += 1
                valid += int(row["valid"])
                species = db["species"][i].tolist()
                counts = db["counts_conv"][i].tolist()
                if (
                    row["spacegroup"] != db["sg"][i].item() + 1
                    or row["atom_types"] != [a for a in species if a]
                    or row["atom_counts"] != [n for n in counts if n]
                ):
                    continue
                if row["class_id"] != int(db["vcls"][i]):
                    continue
                ang = np.array(row["angles"])
                lengths = np.array(row["lengths"])
                if (
                    not np.isfinite(np.r_[ang, lengths]).all()
                    or min(lengths) <= 0
                    or np.max(abs(ang - db["conv_angles"][i].numpy())) > 2
                ):
                    continue
                truth = Lattice.from_parameters(
                    *db["conv_lengths"][i].tolist(), *db["conv_angles"][i].tolist()
                )
                pred = Lattice.from_parameters(*lengths, *ang)
                if pred.volume > 0:
                    ratio = lengths / truth.abc * (truth.volume / pred.volume) ** (1 / 3)
                    correct += int(np.max(abs(np.log(ratio))) <= 0.05)
    return dict(n=total, joint=correct / total, valid=valid / total)


def checkpoint(model):
    return dict(
        latent=256,
        lookahead=True,
        lattice_token=True,
        scaler=(model.scaler.mean, model.scaler.std),
        state=model.state_dict(),
    )


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def persist(path, cursor, net, ema, optimizer):
    save(
        dict(
            cursor=cursor, model=net.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict()
        ),
        path,
    )


def fit(args, ds, device, rank, world):
    from .cgtnet import CGTEncoder

    out = args.output
    entries = ds["train"]
    statfile = out / "statistics.pt"
    if rank == 0 and not statfile.exists():
        save(statistics(args.data, entries), statfile)
    if world > 1:
        dist.barrier()
    stats, refs = read(statfile)
    refs = tuple(t.to(device) for t in refs)
    torch.manual_seed(args.seed)
    net = CIVAE(stats, CGTEncoder()).to(device)
    stages = [("backbone", args.epochs)]
    if not args.backbone_only:
        stages.extend([("feasibility", 1), ("class", 1), ("distribution", 1)])
    for stage, epochs in stages:
        root = out / stage
        root.mkdir(exist_ok=True)
        last = root / "progress.pt"
        done = root / "complete.json"
        best = root / "best.pt"
        if not done.exists():
            finetune = stage != "backbone"
            for name, p in net.named_parameters():
                p.requires_grad_(
                    not finetune or not name.startswith(("encoder.", "enc_", "fc_mu.", "fc_var."))
                )
            train = Objective(net, stage, refs, device)
            if world > 1:
                train = DistributedDataParallel(
                    train,
                    device_ids=[device.index] if device.type == "cuda" else None,
                    broadcast_buffers=False,
                )
            params = [p for p in net.parameters() if p.requires_grad]
            optim = torch.optim.AdamW(
                params, lr=2e-5 if finetune else 3e-4, betas=(0.9, 0.95), weight_decay=0.01
            )
            ema = copy.deepcopy(net).eval().requires_grad_(False)
            cursor = dict(epoch=0, pos=0, step=0, score=-1.0, stale=0, loss=0.0, batches=0)
            if last.exists():
                state = read(last)
                net.load_state_dict(state["model"])
                ema.load_state_dict(state["ema"])
                optim.load_state_dict(state["optimizer"])
                cursor = state["cursor"]
                del state

            for epoch in range(cursor["epoch"], epochs):
                if epoch >= 10 and cursor["stale"] >= 5:
                    break
                order = np.random.default_rng(args.seed + epoch).permutation(len(entries))
                net.train()
                if finetune:
                    net.encoder.eval()
                for pos in range(cursor["pos"], len(entries)):
                    entry = entries[order[pos]]
                    db = load(args.data, entry)
                    seq = list(slices(entry["n"], args.batch_size, rank, world))
                    shard_loss = torch.zeros((), device=device, dtype=torch.float64)
                    torch.manual_seed(args.seed + cursor["step"] * world + rank)
                    for j, (lo, hi, weight) in enumerate(seq):
                        progress = epoch + (pos + j / len(seq)) / len(entries)
                        beta = 0.02
                        if not finetune:
                            beta *= min(1.0, progress / 2)
                            optim.param_groups[0]["lr"] = (
                                3e-4
                                * min(1.0, (cursor["step"] + 1) / 500)
                                * (0.55 + 0.45 * math.cos(math.pi * progress / epochs))
                            )
                        optim.zero_grad(set_to_none=True)
                        loss = train(batch(db, lo, hi, device), beta) * weight
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"Invalid loss at {stage} step {cursor['step']}")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                        optim.step()
                        with torch.no_grad():
                            torch._foreach_lerp_(
                                list(ema.parameters()),
                                list(net.parameters()),
                                0.01 if finetune else 0.001,
                            )
                        shard_loss += loss.detach()
                        cursor["batches"] += 1
                        cursor["step"] += 1
                    cursor["pos"] = pos + 1
                    if world > 1:
                        dist.all_reduce(shard_loss, op=dist.ReduceOp.SUM)
                    cursor["loss"] += shard_loss.item() / world
                    if rank == 0:
                        persist(last, cursor, net, ema, optim)
                if rank == 0:
                    metrics = validate(ema, args.data, ds["validation"], args.batch_size, device)
                    if metrics["joint"] > cursor["score"]:
                        cursor.update(score=metrics["joint"], stale=0)
                        save(checkpoint(ema), best)
                    else:
                        cursor["stale"] += 1
                    report = dict(
                        stage=stage,
                        epoch=epoch + 1,
                        step=cursor["step"],
                        validation=metrics,
                        train_loss=cursor["loss"] / cursor["batches"],
                    )
                    print(json.dumps(report), flush=True)
                    write_json(root / f"epoch-{epoch + 1:03d}.json", report)
                    cursor.update(epoch=epoch + 1, pos=0, loss=0.0, batches=0)
                    persist(last, cursor, net, ema, optim)
                if world > 1:
                    box = [cursor]
                    dist.broadcast_object_list(box, src=0)
                    cursor = box[0]
            if rank == 0:
                write_json(done, dict(score=cursor["score"], sha256=digest(best)))
            del train, optim, ema
        if world > 1:
            dist.barrier()
        if digest(best) != json.loads(done.read_text())["sha256"]:
            raise ValueError(f"Damaged {best}")
        net.load_state_dict(read(best)["state"])
    return net.eval()


def parser():
    p = argparse.ArgumentParser(prog="scgen train", description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    p.add_argument("--seed", type=int, default=20270111)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30, help="Maximum backbone epochs")
    p.add_argument("--backbone-only", action="store_true", help="Stop after fitting the joint VAE")
    p.add_argument("--flow-epochs", type=int, default=3)
    p.add_argument("--calibration-samples", type=int, default=4096, help="Per prior")
    p.add_argument("--calibration-steps", type=int, default=200)
    return p


def main(argv):
    p = parser()
    args = p.parse_args(argv)
    if (
        min(
            args.epochs,
            args.batch_size,
            args.flow_epochs,
            args.calibration_samples,
            args.calibration_steps,
        )
        < 1
    ):
        p.error("Training budgets must be positive")
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cpu")
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    path = args.data / "manifest.json"
    ds = json.loads(path.read_text())
    spec = {k: v for k, v in vars(args).items() if k not in ("data", "output")}
    spec.update(world=world, manifest=digest(path))
    args.output.mkdir(exist_ok=True, parents=True)
    config = args.output / "training.json"
    done = args.output / "complete.json"
    if not config.exists() and any(args.output.iterdir()):
        raise ValueError("Choose an empty run directory or resume an existing training run.")
    if config.exists() and json.loads(config.read_text()) != spec:
        raise ValueError("Training data or settings changed. Choose another output directory.")
    if done.exists():
        hashes = json.loads(done.read_text())["sha256"]
        for name in ["model.pt"] if args.backbone_only else ["model.pt", "flow.pt"]:
            if digest(args.output / name) != hashes[name]:
                raise ValueError(f"Damaged training output: {name}")
        if rank == 0:
            print("Training complete", args.output / "model.pt")
        return
    if world > 1:
        dist.init_process_group(args.backend, timeout=timedelta(hours=2))
    try:
        if rank == 0:
            write_json(config, spec)
        if world > 1:
            dist.barrier()
        net = fit(args, ds, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()
    if rank == 0:
        if not args.backbone_only:
            from .prior import calibrate

            calibrate(net, args, ds, device)
        metrics = validate(net, args.data, ds["validation"], args.batch_size, device)
        save(checkpoint(net), args.output / "model.pt")
        hashes = {"model.pt": digest(args.output / "model.pt")}
        if not args.backbone_only:
            hashes["flow.pt"] = digest(args.output / "flow.pt")
        write_json(done, dict(validation=metrics, sha256=hashes))
        print("Final validation", json.dumps(metrics), flush=True)
        print("Saved", args.output / "model.pt", flush=True)
