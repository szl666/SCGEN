"""Transformer CIVAE for conventional crystal information."""

import math
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..crystal_geometry import symmetry_consistent_lattice

LOGVAR_CLAMP = 8.0

MAX_SLOTS = 7
MAX_COUNT = 128
SYSTEM_OF_SG = np.array(
    [
        next(
            code
            for top, code in [(2, 0), (15, 1), (74, 2), (142, 3), (167, 4), (194, 5), (230, 6)]
            if n <= top
        )
        for n in range(1, 231)
    ]
)
# free lattice parameters (a, b, c, alpha, beta, gamma) of the conventional standard cell per crystal system
FREE = torch.tensor(
    [
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 0, 1, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 0, 0, 0, 0, 0],
    ],
    dtype=torch.float32,
)


def build_mlp(in_dim, hidden_dim, fc_num_layers, out_dim):
    mods = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
    for _ in range(fc_num_layers - 1):
        mods += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    mods += [nn.Linear(hidden_dim, out_dim)]
    return nn.Sequential(*mods)


def assemble(lengths, angles, system):
    """Conventional lattice from the free parameters of each crystal system."""
    a, b, c = lengths[:, 0], lengths[:, 1], lengths[:, 2]
    al, be, ga = angles[:, 0], angles[:, 1], angles[:, 2]
    s = system
    ninety = torch.full_like(al, 90.0)
    b = torch.where(s >= 3, a, b)
    c = torch.where(s == 6, a, c)
    al = torch.where(s >= 1, ninety, al)
    be = torch.where(s >= 2, ninety, be)
    ga = torch.where(s >= 1, ninety, ga)
    ga = torch.where((s == 4) | (s == 5), torch.full_like(ga, 120.0), ga)
    return torch.stack([a, b, c], 1), torch.stack([al, be, ga], 1)


class Scaler(nn.Module):
    def __init__(self, stats=None):
        super().__init__()
        mean, std = stats if stats is not None else (torch.zeros(6), torch.ones(6))
        if (
            mean.shape != (6,)
            or std.shape != (6,)
            or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all()
            or not (std > 0).all()
        ):
            raise ValueError("Invalid lattice statistics")
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

    def fwd(self, x):
        return (x - self.mean) / self.std

    def inv(self, x):
        return x * self.std + self.mean


def lattice_targets(batch):
    n = batch.num_atoms_conv.float().view(-1, 1)
    return torch.cat([torch.log(batch.conv_lengths / n ** (1 / 3)), batch.conv_angles], 1)


@lru_cache(maxsize=None)
def _group(sg):
    from pyxtal.symmetry import Group

    return Group(int(sg))


@lru_cache(maxsize=2_000_000)
def compatible(sg, counts):
    """PyXtal compatibility of conventional-cell counts with space group sg (1-based), as the builder tests."""
    try:
        return bool(_group(sg).check_compatible(list(counts))[0])
    except Exception:  # noqa: BLE001
        return False


@lru_cache(maxsize=None)
def _ox_states(z):
    from pymatgen.core import Element

    if not 1 <= int(z) <= 118:
        return (0,)
    e = Element.from_Z(int(z))
    s = set(e.icsd_oxidation_states) | set(e.common_oxidation_states)
    return tuple(sorted(int(x) for x in s)) or (0,)


@lru_cache(maxsize=None)
def _is_metal(z):
    from pymatgen.core import Element

    return 1 <= int(z) <= 118 and bool(Element.from_Z(int(z)).is_metal)


@lru_cache(maxsize=None)
def _charge_sums(z, n):
    """Every total charge of n atoms of element z, each atom in one of its oxidation states."""
    st = _ox_states(z)
    lo, steps = min(st), sorted({q - min(st) for q in st})
    reach = {0}
    for _ in range(n):
        reach = {r + s for r in reach for s in steps}
    return frozenset(n * lo + r for r in reach)


@lru_cache(maxsize=4_000_000)
def valence_class(items):
    """items: tuple of (Z, n). 0 alloy, 1 balanced, 2 other; -1 for an empty composition."""
    if not items:
        return -1
    if all(_is_metal(z) for z, _ in items):
        return 0
    total = {0}
    for z, n in sorted(items, key=lambda t: -t[1]):
        total = {a + b for a in total for b in _charge_sums(z, int(n))}
    return 1 if 0 in total else 2


def metal_mask():
    return torch.tensor([False] + [_is_metal(z) for z in range(1, 120)])


Q_LO, Q_HI = -4096, 6400  # prefix charge sums kept (7 x 128 atoms, states -4..+7)
K_LO, K_HI = -4 * MAX_COUNT, 7 * MAX_COUNT  # charges of c <= MAX_COUNT atoms of one element
LQ, KW = Q_HI - Q_LO + 1, K_HI - K_LO + 1
FFT_N = 1 << (LQ + KW - 2).bit_length()


@lru_cache(maxsize=None)
def charge_table():
    """(120, MAX_COUNT+1, KW) bool: index t is charge t + K_LO reachable by c atoms of element z, each atom in one
    of its states (the same sets as _charge_sums; c = 0 gives {0})."""
    T = np.zeros((120, MAX_COUNT + 1, KW), bool)
    for z in range(120):
        st = np.array(_ox_states(z))
        if st.min() < -4 or st.max() > 7:
            raise ValueError(f"oxidation states of Z={z} outside -4..+7")
        one = np.zeros(st.max() - st.min() + 1, np.int64)
        one[st - st.min()] = 1
        reach = np.ones(1, np.int64)
        T[z, 0, -K_LO] = True
        for c in range(1, MAX_COUNT + 1):
            reach = (np.convolve(reach, one) > 0).astype(np.int64)
            lo = c * int(st.min()) - K_LO
            T[z, c, lo : lo + len(reach)] = reach.astype(bool)
    return T


def angle_histogram_loss(logits, angles, free):
    """Gaussian histogram targets in degrees. Fixed angles supply no gradients."""
    edges = torch.arange(181, device=angles.device, dtype=torch.float32)
    cdf = torch.special.ndtr(edges - angles.float().unsqueeze(-1))
    probs = cdf.diff(dim=-1)
    probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-12)
    ce = -(probs * F.log_softmax(logits.float(), dim=-1)).sum(-1)
    return (ce * free).sum() / free.sum().clamp_min(1)


def valid_metric(lengths, angles, sg):
    if not (
        np.isfinite(lengths).all() and np.all(lengths > 0) and np.all((angles > 0) & (angles < 180))
    ):
        return False
    cos = np.cos(np.deg2rad(angles))
    if 1 + 2 * np.prod(cos) - np.sum(cos**2) <= 1e-10:
        return False
    try:
        cell = np.asarray(symmetry_consistent_lattice(lengths, angles, sg).get_para(degree=True))
    except ValueError:
        return False
    return bool(np.all(abs(cell[:3] - lengths) <= 1e-4) and np.all(abs(cell[3:] - angles) <= 1e-3))


class CIVAE(nn.Module):
    """Decode z to symmetry, chemical class, species, counts and lattice parameters.

    The optional structure encoder contributes to the posterior during training.
    Sampling only requires the decoder and the fitted lattice statistics.
    """

    latent_dim = 256

    def __init__(self, scaler=None, encoder=None):
        super().__init__()
        latent, hidden, mdn_k, d, layers, heads, mem_tokens = 256, 256, 4, 512, 4, 8, 4
        self.encoder = encoder
        self.k = mdn_k
        self.scaler = Scaler(scaler)
        self.fc_mu, self.fc_var = nn.Linear(latent, latent), nn.Linear(latent, latent)
        self.enc_sg = nn.Embedding(230, 64)
        self.enc_el = nn.Embedding(120, 64)
        self.enc_ct = nn.Embedding(MAX_COUNT + 1, 32)
        self.enc_slot = build_mlp(96, hidden, 1, hidden)
        self.enc_sym = build_mlp(64 + hidden + 8, hidden, 2, latent)
        self.d, self.m = d, mem_tokens
        self.lattice_token, self.angle_aux = True, 0.5
        self.bos, self.mem = nn.Linear(latent, d), nn.Linear(latent, mem_tokens * d)
        self.sg_tok, self.cls_tok = nn.Embedding(230, d), nn.Embedding(3, d)
        self.el_emb, self.ct_emb = nn.Embedding(120, 64), nn.Embedding(MAX_COUNT + 1, 32)
        self.tok = nn.Linear(64 + 32, d)
        layer = nn.TransformerDecoderLayer(
            d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True
        )
        self.tf = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.sg_out, self.cls_out, self.type_out = nn.Linear(d, 230), nn.Linear(d, 3), nn.Linear(d, 120)
        self.count_out = build_mlp(d + 64, hidden, 1, MAX_COUNT + 1)
        self.fc_lattice = build_mlp(d + 2, hidden, 3, mdn_k * 13)
        self.register_buffer("metal", metal_mask(), persistent=False)
        self.P = 4
        self.nel_tok, self.nel_out = nn.Embedding(MAX_SLOTS + 1, self.d), nn.Linear(self.d, MAX_SLOTS)
        self.pos = nn.Embedding(self.P + MAX_SLOTS, self.d)
        L = self.P + MAX_SLOTS + 1
        with torch.random.fork_rng(devices=[]):
            if self.lattice_token:
                self.lattice_query = nn.Parameter(torch.randn(self.d))
            if self.angle_aux:
                self.angle_head = nn.Linear(self.d, 3 * 180)
        self.register_buffer(
            "causal", torch.triu(torch.full((L, L), float("-inf")), 1), persistent=False
        )
        self.register_buffer("ctab", torch.as_tensor(charge_table()).float(), persistent=False)
        z = torch.arange(120)
        ok = (z >= 1) & (z <= 118)
        heavier = lambda m: torch.tensor([int((m & (z > i)).sum()) for i in range(120)])  # noqa: E731
        self.register_buffer("heavier_any", heavier(ok), persistent=False)
        self.register_buffer("heavier_metal", heavier(ok & self.metal), persistent=False)

    @classmethod
    def from_checkpoint(cls, path, device="cpu", *, with_encoder=False):
        """Load the decoder alone for generation, or include the graph encoder for reconstruction."""
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck.get("latent") != cls.latent_dim or not ck.get("lookahead") or not ck.get("lattice_token"):
            raise ValueError(
                "Expected a 256-dimensional CIVAE with charge constraints and a lattice token"
            )
        state = ck["state"]
        encoder = None
        if with_encoder:
            from .cgtnet import CGTEncoder

            encoder = CGTEncoder()
            # Some full checkpoints include unused property prediction heads.
            unused = (
                "encoder.net.readout.",
                "encoder.net.descriptor_",
                "encoder.net.gnn_residual_scale",
            )
            state = {k: v for k, v in state.items() if not k.startswith(unused)}
        else:
            state = {k: v for k, v in state.items() if not k.startswith("encoder.")}
        model = cls(scaler=ck["scaler"], encoder=encoder).float()
        model.load_state_dict(state, strict=True)
        return model.eval().to(device)

    @torch.no_grad()
    def decode(self, z, *, force_class=None):
        """Return one record per input in order, including invalid compositions."""
        z = torch.as_tensor(z, device=self.bos.weight.device, dtype=torch.float32)
        if z.ndim != 2 or z.shape[1] != self.latent_dim or not len(z) or not z.isfinite().all():
            raise ValueError("Expected a finite, nonempty [N,256] latent matrix")
        data = self._decode_path(z, force_class)
        records = []
        for i, comp in enumerate(data["comps"]):
            sg = int(data["sg"][i]) + 1
            cls = int(data["cls"][i])
            lengths, angles = data["lengths"][i], data["angles"][i]
            valid = (
                not data["dead"][i]
                and cls in (0, 1)
                and bool(comp)
                and compatible(sg, tuple(comp.values()))
                and valid_metric(lengths, angles, sg)
            )
            records.append(
                dict(
                    spacegroup=sg,
                    atom_types=list(comp),
                    atom_counts=list(comp.values()),
                    lengths=lengths.tolist(),
                    angles=angles.tolist(),
                    class_id=cls,
                    valid=bool(valid),
                )
            )
        return records

    def _training_masks(self, batch):
        """Valid multiplicities for each teacher-forced prefix, or precomputed batch masks."""
        if hasattr(batch, "wyckoff_masks"):
            return batch.wyckoff_masks.bool()
        masks = []
        for sg, counts in zip(batch.sg.tolist(), batch.counts_conv.tolist(), strict=True):
            prefix = ()
            for count in counts:
                masks.append(
                    [False] + [compatible(sg + 1, prefix + (k,)) for k in range(1, MAX_COUNT + 1)]
                    if count
                    else [False] * (MAX_COUNT + 1)
                )
                if count:
                    prefix += (int(count),)
        return torch.tensor(masks, device=batch.sg.device).reshape(-1, MAX_SLOTS, MAX_COUNT + 1)

    def sym_path(self, batch):
        """The symmetry branch's contribution to the pre-head features (no dropout)."""
        species, counts = batch.species, batch.counts_conv.long().clamp(0, MAX_COUNT)
        real = (species > 0).float().unsqueeze(-1)
        slot = self.enc_slot(torch.cat([self.enc_el(species), self.enc_ct(counts)], -1))
        pooled = (slot * real).sum(1) / real.sum(1).clamp_min(1)
        lat = self.scaler.fwd(lattice_targets(batch)) * FREE.to(batch.sg.device)[batch.system]
        n = (counts * (species > 0)).sum(1).clamp_min(1).float()
        ne = (species > 0).sum(1).float()
        return self.enc_sym(
            torch.cat(
                [self.enc_sg(batch.sg), pooled, lat, torch.log(n).unsqueeze(1), ne.unsqueeze(1) / 7], 1
            )
        )

    def encode(self, batch):
        h = self.encoder(batch) if self.encoder is not None else 0.0
        s = self.sym_path(batch)
        h = h + s
        return self.fc_mu(h), self.fc_var(h).clamp(-LOGVAR_CLAMP, LOGVAR_CLAMP)

    def _lattice_out(self, h_end, species, counts):
        n = (counts * (species > 0)).sum(1).clamp_min(1).float()
        ne = (species > 0).sum(1).float()
        return self.fc_lattice(torch.cat([h_end, torch.log(n).unsqueeze(1), ne.unsqueeze(1) / 7], 1))

    def _hidden(self, z, sg=None, cls=None, nel=None, el=None, ct=None, *, lattice_n=None):
        B = z.shape[0]
        x = [self.bos(z).unsqueeze(1)]
        if sg is not None:
            x.append(self.sg_tok(sg).unsqueeze(1))
            if cls is not None:
                x.append(self.cls_tok(cls).unsqueeze(1))
                if nel is not None:
                    x.append(self.nel_tok(nel).unsqueeze(1))
                    if el is not None and el.shape[1]:
                        x.append(self.tok(torch.cat([self.el_emb(el), self.ct_emb(ct)], -1)))
        x = torch.cat(x, 1)
        T = x.shape[1]
        x = x + self.pos.weight[:T].unsqueeze(0)
        if self.lattice_token and lattice_n is not None:
            # Replace the first pad, or append for full-length records. The query is
            # shared across lengths and only attends to the real prefix and itself.
            x = F.pad(x, (0, 0, 0, 1))
            x[torch.arange(B, device=z.device), self.P + lattice_n] = self.lattice_query
            T += 1
        return self.norm(self.tf(x, self.mem(z).view(B, self.m, self.d), tgt_mask=self.causal[:T, :T]))

    def _read_lattice(self, h, n):
        pos = self.P - 1 + n + int(self.lattice_token)
        return h[torch.arange(len(n), device=h.device), pos]

    def _add_atoms(self, S, el, ct):
        """S (B, LQ) 0/1 over charges Q_LO..Q_HI; returns the set after adding ct atoms of el."""
        K = self.ctab[el, ct]
        out = torch.fft.irfft(torch.fft.rfft(S, FFT_N) * torch.fft.rfft(K, FFT_N), FFT_N)
        return (out[:, -K_LO : -K_LO + LQ] > 0.5).float()

    def _empty_set(self, B, dev):
        S = self.ctab.new_zeros((B, LQ), device=dev)
        S[:, -Q_LO] = 1.0
        return S

    def _close_ok(self, S, cls, pre_nonmetal):
        """(B, 120, MAX_COUNT+1) bool: adding c atoms of z as the last element gives a composition of class cls."""
        B = S.shape[0]
        flip = S[:, -K_HI - Q_LO : -K_LO - Q_LO + 1].flip(1)  # flip[t] = S at charge -(t + K_LO)
        zero = (flip @ self.ctab.view(-1, KW).T).view(B, 120, MAX_COUNT + 1) > 0.5
        nonalloy = (pre_nonmetal.view(-1, 1) | ~self.metal.view(1, -1)).unsqueeze(-1)
        c = cls.view(-1, 1, 1)
        ok = torch.where(
            c == 0,
            (self.metal.view(1, -1) & ~pre_nonmetal.view(-1, 1)).unsqueeze(-1).expand_as(zero),
            torch.where(c == 1, zero & nonalloy, ~zero & nonalloy),
        )
        ok = ok & (torch.arange(120, device=S.device) <= 118).view(1, -1, 1)
        ok[..., 0] = False
        return ok

    def loss(self, batch, beta, w, *, posterior=None, physics=False):
        mu, logvar = self.encode(batch) if posterior is None else posterior
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        kld = torch.mean(-0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp(), 1))
        B, dev = z.shape[0], z.device
        species = batch.species
        counts = batch.counts_conv.long().clamp(0, MAX_COUNT)
        cls = batch.vcls
        real = species > 0
        n = real.sum(1)
        h = self._hidden(z, batch.sg, cls, n, species, counts, lattice_n=n)
        sp = F.cross_entropy(self.sg_out(h[:, 0]), batch.sg)
        cls_loss = F.cross_entropy(self.cls_out(h[:, 1]), cls)
        nel_loss = F.cross_entropy(self.nel_out(h[:, 2]), n - 1)
        hs = h[:, self.P - 1 :]  # (B, MAX_SLOTS+1, d): before slot k
        ks = torch.arange(MAX_SLOTS, device=dev).view(1, -1)
        rem = n.view(-1, 1) - 1 - ks  # elements still to come after slot k
        is_last = rem == 0
        ar = torch.arange(120, device=dev).view(1, 1, -1)
        prev = torch.cummax(torch.cat([torch.zeros_like(species[:, :1]), species[:, :-1]], 1), 1).values
        alloy = (cls == 0).view(-1, 1)
        heav = torch.where(alloy, self.heavier_metal.view(1, -1), self.heavier_any.view(1, -1))
        allowed = (
            (ar > prev.unsqueeze(-1))
            & (ar >= 1)
            & (ar <= 118)
            & (heav.unsqueeze(1) >= rem.clamp_min(0).unsqueeze(-1))
        )
        allowed &= ~alloy.unsqueeze(-1) | self.metal.view(1, 1, -1)
        rows = self._training_masks(batch)  # (B, MAX_SLOTS, MAX_COUNT+1)
        allowed &= rows[..., 1:].any(-1, keepdim=True)
        S = self._empty_set(B, dev)
        pre_nonmetal = torch.zeros(B, dtype=torch.bool, device=dev)
        for j in range(MAX_SLOTS - 1):
            inpre = j < n - 1
            S = self._add_atoms(
                S, torch.where(inpre, species[:, j], 0), torch.where(inpre, counts[:, j], 0)
            )
            pre_nonmetal |= inpre & ~self.metal[species[:, j]]
        bi = torch.arange(B, device=dev)
        if physics:
            possible = allowed[bi, n - 1]
        ok = self._close_ok(S, cls, pre_nonmetal) & rows[bi, n - 1].unsqueeze(1)  # (B, 120, MAX_COUNT+1)
        allowed = torch.where(is_last.unsqueeze(-1), allowed & ok.any(-1).unsqueeze(1), allowed)
        viol = (~allowed.gather(2, species.unsqueeze(-1)).squeeze(-1) & real).sum()
        allowed = allowed.scatter(2, species.unsqueeze(-1), True)
        raw_el = self.type_out(hs[:, :MAX_SLOTS])
        el_logits = raw_el.masked_fill(~allowed, -1e4)
        types = (
            F.cross_entropy(el_logits.reshape(-1, 120), species.reshape(-1), reduction="none")
            * real.reshape(-1).float()
        ).sum() / real.float().sum()
        raw_ct = self.count_out(torch.cat([hs[:, :MAX_SLOTS], self.el_emb(species)], 2))
        cmask = rows.clone()
        cmask[..., 0] = False
        last_el = species[bi, n - 1]
        cmask = torch.where(is_last.unsqueeze(-1), cmask & ok[bi, last_el].unsqueeze(1), cmask)
        viol = viol + (~cmask.gather(2, counts.unsqueeze(-1)).squeeze(-1) & real).sum()
        cmask = cmask.scatter(2, counts.unsqueeze(-1), True)
        cl = raw_ct.masked_fill(~cmask, -1e4)
        cts = (
            F.cross_entropy(cl.reshape(-1, MAX_COUNT + 1), counts.reshape(-1), reduction="none")
            * real.reshape(-1).float()
        ).sum() / real.float().sum()
        end = self._read_lattice(h, n)
        out = self._lattice_out(end, species, counts)
        target = self.scaler.fwd(lattice_targets(batch))
        mask = FREE.to(dev)[batch.system]
        K = self.k
        logit, mean, logsig = (
            out[:, :K],
            out[:, K : 7 * K].view(-1, K, 6),
            out[:, 7 * K :].view(-1, K, 6).clamp(-5, 3),
        )
        lp = (
            -0.5 * ((target.unsqueeze(1) - mean) / logsig.exp()) ** 2
            - logsig
            - 0.5 * math.log(2 * math.pi)
        )
        lp = (lp * mask.unsqueeze(1)).sum(2) + F.log_softmax(logit, 1)
        lat = -(torch.logsumexp(lp, 1) / mask.sum(1)).mean()
        total = (
            w["lattice_nll"] * lat
            + w["type"] * types
            + w["count"] * cts
            + w["sp"] * sp
            + w.get("cls", 1.0) * cls_loss
            + w.get("nel", 1.0) * nel_loss
            + beta * kld
        )
        extra = {}
        if physics:
            from .objectives import charge_cost, count_cost

            last = hs[bi, n - 1]
            emb = self.el_emb.weight
            joint = self.count_out(
                torch.cat([last[:, None].expand(-1, len(emb), -1), emb[None].expand(B, -1, -1)], -1)
            )
            wy = count_cost(raw_ct, rows, counts)
            charge = charge_cost(
                raw_el[bi, n - 1], joint, possible, rows[bi, n - 1], ok, cls, last_el, counts[bi, n - 1]
            )
            for key, (cost, active) in (("wyckoff", wy), ("charge", charge)):
                penalty = cost.masked_fill(~active, 0.0).sum() / active.sum().clamp_min(1)
                extra[key] = penalty.item()
                total = total + 0.25 * penalty
        if self.angle_aux:
            aux = angle_histogram_loss(
                self.angle_head(end).view(B, 3, 180), batch.conv_angles, mask[:, 3:]
            )
            total = total + self.angle_aux * aux
            extra["angle_hist"] = aux.item()
        return total, dict(
            loss=total.item(),
            natom=0.0,
            lattice=lat.item(),
            type=types.item(),
            count=cts.item(),
            sp=sp.item(),
            cls=cls_loss.item(),
            nel=nel_loss.item(),
            kld=kld.item(),
            mask_violations=float(viol),
            **extra,
        )

    @torch.no_grad()
    def _decode_path(self, z, force_class=None):
        B, dev = z.shape[0], z.device
        sg = self.sg_out(self._hidden(z)[:, 0]).argmax(1)
        sg1 = (sg + 1).cpu().numpy()
        cl = self.cls_out(self._hidden(z, sg)[:, 1])
        cls = cl.argmax(1) if force_class is None else sg.new_full((B,), force_class)
        cls_np = cls.cpu().numpy()
        nel = self.nel_out(self._hidden(z, sg, cls)[:, 2])
        n = nel.argmax(1) + 1
        n_np = n.cpu().numpy()
        el_t = torch.zeros(B, 0, dtype=torch.long, device=dev)
        ct_t = torch.zeros(B, 0, dtype=torch.long, device=dev)
        prev = torch.zeros(B, dtype=torch.long, device=dev)
        dead = np.zeros(B, bool)
        S = self._empty_set(B, dev)
        pre_nonmetal = torch.zeros(B, dtype=torch.bool, device=dev)
        prefix = [[] for _ in range(B)]
        ar = torch.arange(120, device=dev).view(1, -1)
        alloy = (cls == 0).view(-1, 1)
        heav = torch.where(alloy, self.heavier_metal.view(1, -1), self.heavier_any.view(1, -1))
        for k in range(int(n_np.max())):
            active_np = (k < n_np) & ~dead
            active = torch.as_tensor(active_np, device=dev)
            hk = self._hidden(z, sg, cls, n, el_t, ct_t)[:, self.P - 1 + k]
            rem = n - 1 - k
            allowed = (
                (ar > prev.view(-1, 1))
                & (ar >= 1)
                & (ar <= 118)
                & (heav >= rem.clamp_min(0).view(-1, 1))
            )
            allowed &= ~alloy | self.metal.view(1, -1)
            cmasks = np.ones((B, MAX_COUNT + 1), bool)
            cmasks[:, 0] = False
            cm = torch.as_tensor(cmasks, device=dev)
            allowed &= cm[:, 1:].any(1, keepdim=True)
            raw_type = self.type_out(hk)
            last = (rem == 0) & active
            ok = None
            if bool(last.any()):
                ok = self._close_ok(S, cls, pre_nonmetal) & cm.unsqueeze(1)
                allowed = torch.where(last.view(-1, 1), allowed & ok.any(-1), allowed)
            allowed &= active.view(-1, 1)
            none = active & ~allowed.any(1)
            elog = raw_type.masked_fill(~allowed, -1e9)
            el = elog.argmax(1)
            el = torch.where(active & ~none, el, torch.zeros_like(el))
            cmask_el = (
                cm
                if ok is None
                else torch.where(last.view(-1, 1), cm & ok[torch.arange(B, device=dev), el], cm)
            )
            raw_count = self.count_out(torch.cat([hk, self.el_emb(el)], 1))
            clog = raw_count.masked_fill(~cmask_el, -1e9)
            ct = torch.where(el > 0, clog.argmax(1), torch.zeros_like(el))
            el_np, ct_np, none_np = el.cpu().numpy(), ct.cpu().numpy(), none.cpu().numpy()
            if active_np.any():
                order = torch.argsort(clog[:, 1:], 1, descending=True).cpu().numpy() + 1
                okc = cmask_el.cpu().numpy()
                for i in np.nonzero(el_np > 0)[0]:
                    pre = tuple(c for _, c in prefix[i])
                    pick = next(
                        (
                            int(c)
                            for c in order[i]
                            if okc[i, c] and compatible(int(sg1[i]), pre + (int(c),))
                        ),
                        -1,
                    )
                    if pick > 0:
                        ct_np[i] = pick
                    else:
                        el_np[i], ct_np[i], none_np[i] = 0, 0, True
            dead |= none_np
            el, ct = torch.as_tensor(el_np, device=dev), torch.as_tensor(ct_np, device=dev)
            for i in np.nonzero(el_np > 0)[0]:
                prefix[i].append((int(el_np[i]), int(ct_np[i])))
            S = torch.where((el > 0).view(-1, 1), self._add_atoms(S, el, ct), S)
            pre_nonmetal |= (el > 0) & ~self.metal[el]
            prev = torch.where(el > 0, el, prev)
            el_t, ct_t = torch.cat([el_t, el.unsqueeze(1)], 1), torch.cat([ct_t, ct.unsqueeze(1)], 1)
        n_got = torch.tensor([len(p) for p in prefix], device=dev)
        h = self._hidden(z, sg, cls, n, el_t, ct_t, lattice_n=n_got)
        h_end = self._read_lattice(h, n_got)
        comps = [{a: c for a, c in p} for p in prefix]
        mismatch = np.array([valence_class(tuple(p)) != c for p, c in zip(prefix, cls_np)])
        out = self._lattice_out(h_end, el_t, ct_t)
        K = self.k
        best = out[:, :K].argmax(1)
        out = out[:, K : 7 * K].view(-1, K, 6)[torch.arange(B, device=dev), best]
        raw = self.scaler.inv(out)
        system = torch.as_tensor(SYSTEM_OF_SG, device=dev)[sg]
        na = torch.tensor([max(sum(c.values()), 1) for c in comps], device=dev, dtype=torch.float32)
        lengths, angles = assemble(
            torch.exp(raw[:, :3]) * na.view(-1, 1) ** (1 / 3), raw[:, 3:].clone(), system
        )
        return dict(
            sg=sg.cpu().numpy(),
            lengths=lengths.cpu().numpy(),
            angles=angles.cpu().numpy(),
            comps=comps,
            cls=cls_np,
            dead=dead | mismatch,
        )
