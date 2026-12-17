"""Flow matching between a Gaussian and the aggregated training posterior."""

import math

import torch
from torch import nn


class Velocity(nn.Module):
    """MLP velocity field v(x, t) with residual blocks and a sinusoidal time embedding."""

    def __init__(self, dim, width=1024, blocks=4):
        super().__init__()
        self.t_freq = nn.Parameter(
            torch.exp(torch.linspace(0, math.log(1000.0), 64)), requires_grad=False
        )
        self.inp = nn.Linear(dim + 128, width)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
                )
                for _ in range(blocks)
            ]
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))

    def forward(self, x, t):
        a = t.view(-1, 1) * self.t_freq.view(1, -1)
        h = self.inp(torch.cat([x, torch.sin(a), torch.cos(a)], 1))
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


class FlowPrior:
    def __init__(self, net):
        self.net = net

    @torch.no_grad()
    def __call__(self, u, steps=100):
        x, dt = u.clone(), 1.0 / steps
        for k in range(steps):  # Heun
            t = torch.full((len(x),), k * dt, device=x.device)
            v1 = self.net(x, t)
            v2 = self.net(x + dt * v1, t + dt)
            x = x + 0.5 * dt * (v1 + v2)
        return x


def load_prior(path, device):
    model = Velocity(256)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return FlowPrior(model.eval().to(device))


@torch.no_grad()
def posteriors(net, args, ds, device):
    """Stream graph shards into a disk-backed table of Gaussian parameters."""
    import json

    import numpy as np

    from ..quality import write_json
    from .data import batch, load

    dest = args.output / "posterior.bin"
    cursor = args.output / "posterior.json"
    n = sum(row["n"] for row in ds["train"])
    begin = json.loads(cursor.read_text())["rows"] if cursor.exists() else 0
    if begin and dest.stat().st_size != n * 512 * 4:
        raise ValueError("Incomplete posterior file")
    table = np.memmap(dest, mode="r+" if begin else "w+", shape=(n, 2, 256), dtype=np.float32)
    offset = 0
    for entry in ds["train"]:
        end = offset + entry["n"]
        if end > begin:
            db = load(args.data, entry)
            for i in range(0, entry["n"], args.batch_size):
                j = min(entry["n"], i + args.batch_size)
                b = batch(db, i, j, device)
                values = torch.stack(net.encode(b), 1).cpu()
                if not values.isfinite().all():
                    raise FloatingPointError("Nonfinite posterior")
                table[offset + i : offset + j] = values.numpy()
            table.flush()
            write_json(cursor, dict(rows=end))
        offset = end
    return torch.from_numpy(table)


def train_flow(table, args, device):
    import copy

    from .data import save

    target = args.output / "flow.pt"
    if target.exists():
        return load_prior(target, device)
    seed = args.seed + 3
    torch.manual_seed(seed)
    model = Velocity(256).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0)
    steps = args.flow_epochs * math.ceil(len(table) / 2048)
    schedule = (
        torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=0.001, total_steps=steps, pct_start=max(0.05, min(0.5, 2.0 / steps))
        )
        if steps >= 4
        else None
    )
    path = args.output / "flow-progress.pt"
    done = 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        if schedule:
            schedule.load_state_dict(state["schedule"])
        done = state["step"]
    step = 0
    for epoch in range(args.flow_epochs):
        indices = torch.randperm(len(table), generator=torch.Generator().manual_seed(seed + epoch))
        for ids in indices.split(2048):
            step += 1
            if step <= done:
                continue
            gen = torch.Generator(device=device).manual_seed(seed + step)
            mu, lv = table[ids].to(device).unbind(1)
            x1 = mu + torch.randn(mu.shape, device=device, generator=gen) * (0.5 * lv).exp()
            x0 = torch.randn(mu.shape, device=device, generator=gen)
            t = torch.rand(len(ids), device=device, generator=gen)
            loss = nn.functional.mse_loss(model(x0 + t[:, None] * (x1 - x0), t), x1 - x0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if schedule:
                schedule.step()
            with torch.no_grad():
                for a, b in zip(ema.parameters(), model.parameters(), strict=True):
                    a.lerp_(b, 0.001)
            if step % 500 == 0 or step == steps:
                save(
                    dict(
                        model=model.state_dict(),
                        ema=ema.state_dict(),
                        optimizer=opt.state_dict(),
                        schedule=schedule.state_dict() if schedule else None,
                        step=step,
                    ),
                    path,
                )
    save(ema.state_dict(), target)
    return FlowPrior(ema)


@torch.no_grad()
def features(net, z):
    sg = net.sg_out(net._hidden(z)[:, 0]).argmax(1)
    return net._hidden(z, sg)[:, 1]


def calibrate(net, args, ds, device):
    """Estimate exact class-conditional CI failure and fit only the class head."""
    from ..quality import write_json
    from .data import save
    from .objectives import divergence, risk

    table = posteriors(net, args, ds, device)
    flow = train_flow(table, args, device)
    net.eval().requires_grad_(False)
    blocks = min(256, args.batch_size)
    post = torch.cat([features(net, b.to(device)) for b in table[:10000, 0].split(blocks)])
    noise = torch.randn(
        args.calibration_samples, 256, generator=torch.Generator().manual_seed(args.seed + 13)
    )
    parts = []
    for name, transform in (("normal", lambda x: x), ("flow", flow)):
        for i, u in enumerate(noise.split(blocks)):
            path = args.output / "labels" / f"{name}-{i:06d}.pt"
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                z = transform(u.to(device))
                labels = [[row["valid"] for row in net.decode(z, force_class=c)] for c in range(3)]
                save((features(net, z).cpu(), torch.tensor(labels, dtype=torch.bool).T), path)
            parts.append(torch.load(path, weights_only=True, map_location="cpu"))
    h, good = (torch.cat(group).to(device) for group in zip(*parts, strict=True))
    head = net.cls_out
    ref = head(h).detach()
    refpost = head(post).detach()
    head.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-4, weight_decay=0.0)
    log = []
    for i in range(args.calibration_steps + 1):
        logits = head(h)
        failure = risk(logits, good)
        loss = 0.75 * failure + divergence(logits, ref) + 2 * divergence(head(post), refpost)
        if not torch.isfinite(loss):
            raise FloatingPointError("Invalid calibration loss")
        if i % 50 == 0 or i == args.calibration_steps:
            log.append(dict(step=i, expected_failure=failure.item(), loss=loss.item()))
        if i == args.calibration_steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    write_json(args.output / "calibration.json", log)
