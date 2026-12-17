# Adapted from the MateriaViva CGTNet-XG encoder under CC BY-NC 4.0. See NOTICE.md.
"""Edge-frame SO(2) attention block for CGTNet-XG.

Every edge defines the proper rotation ``R_e = angles_to_matrix(alpha, beta,
0)`` that carries e3nn's polar axis ``y`` onto the periodic edge direction.
Node irreps of both endpoints are rotated into that frame, where rotations
about the edge axis act on each ``(m, -m)`` pair as a 2-D rotation.  A linear
map that commutes with all of those rotations is a "complex" map with shared
``(a, b)`` weights per pair, so mixing across degrees is free for fixed ``|m|``
while different ``|m|`` never mix.  The ``m = 0`` path sees the invariant edge
kernel and both endpoint scalars, and additionally produces the attention
logits and the gates.  Messages are gated, rotated back to the global frame,
softmax-weighted over neighbours and summed.  Because the ``m > 0`` maps are
exactly SO(2)-equivariant, the arbitrary third Euler angle of the frame never
influences the output; the block is therefore exactly ``O(3)``-equivariant.
"""

from __future__ import annotations

import math

import torch
from e3nn import o3
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import scatter
from torch_geometric.utils import softmax as segment_softmax

from .layers import IrrepsRMSNorm, _component_slot_index

_SWAP_XY_FLIP_Z = ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
_J_CACHE: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}


def _swap_matrix(degree: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Representation ``J^l`` of the proper rotation that swaps ``x`` and ``y``.

    ``J`` is an orthogonal involution with ``D_x(b) = J D_y(b) J``.  It is
    solved exactly (float64 least squares) from real spherical harmonics of
    random directions, which avoids e3nn's float32 generator constants.
    """

    key = (degree, dtype, device)
    cached = _J_CACHE.get(key)
    if cached is None:
        generator = torch.Generator().manual_seed(20260901 + degree)
        directions = torch.randn(16 * (2 * degree + 1), 3, generator=generator, dtype=torch.float64)
        swap = torch.tensor(_SWAP_XY_FLIP_Z, dtype=torch.float64)
        before = o3.spherical_harmonics(degree, directions, normalize=True, normalization="component")
        after = o3.spherical_harmonics(
            degree, directions @ swap.T, normalize=True, normalization="component"
        )
        solution = torch.linalg.lstsq(before, after).solution.T
        cached = solution.to(dtype=dtype, device=device)
        _J_CACHE[key] = cached
    return cached


def _y_rotation(degree: int, angle: torch.Tensor) -> torch.Tensor:
    """``D^l`` of a rotation about e3nn's polar ``y`` axis, batched over edges."""

    count = angle.shape[0]
    matrix = angle.new_zeros((count, 2 * degree + 1, 2 * degree + 1))
    matrix[:, degree, degree] = 1.0
    for m in range(1, degree + 1):
        cosine = torch.cos(m * angle)
        sine = torch.sin(m * angle)
        matrix[:, degree - m, degree - m] = cosine
        matrix[:, degree + m, degree + m] = cosine
        matrix[:, degree - m, degree + m] = sine
        matrix[:, degree + m, degree - m] = -sine
    return matrix


def edge_frame_wigner(
    unit_vectors: torch.Tensor,
    lmax: int,
) -> list[torch.Tensor]:
    """Return ``D^l(R_e)`` for ``l = 1..lmax`` with ``R_e y = unit_vector``.

    ``R_e = R_y(alpha) R_x(beta)`` so ``D^l = D_y(alpha) J D_y(beta) J`` with
    only sparse rotations about ``y`` and two small batched products; every
    tensor lives on the edge device.
    """

    alpha, beta = o3.xyz_to_angles(unit_vectors)
    matrices = []
    for degree in range(1, lmax + 1):
        swap = _swap_matrix(degree, unit_vectors.dtype, unit_vectors.device)
        matrices.append(_y_rotation(degree, alpha) @ swap @ _y_rotation(degree, beta) @ swap)
    return matrices


class _ComplexLinear(nn.Module):
    """Linear map on stacked ``(x_{-m}, x_{m})`` pairs.

    The full form multiplies by a complex number, which commutes with rotation about the
    edge axis but NOT with complex conjugation, and conjugation is what a reflection does
    to the pair.  That makes the block SO(3)-equivariant but not O(3)-equivariant, and
    formation energy is invariant under the full O(3): measured on the production
    configuration, a reflection moves the prediction by 2.2e-2 against 8.7e-6 for a
    rotation, and the defect vanishes exactly (1.1e-16) when the m != 0 path is removed.

    ``parity_safe=True`` drops the imaginary weight, leaving one real map applied to each
    member of the pair.  That commutes with conjugation, so parity is restored while the
    m != 0 channels keep carrying information -- unlike truncating to the zonal component,
    which discards them outright.  It halves the mixing parameters of this map.
    """

    def __init__(self, in_channels: int, out_channels: int, parity_safe: bool = False) -> None:
        super().__init__()
        self.parity_safe = bool(parity_safe)
        self.real = nn.Linear(in_channels, out_channels, bias=False)
        self.imag = None if self.parity_safe else nn.Linear(in_channels, out_channels, bias=False)

    def forward(
        self, negative: torch.Tensor, positive: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.imag is None:
            return self.real(negative), self.real(positive)
        out_negative = self.real(negative) - self.imag(positive)
        out_positive = self.imag(negative) + self.real(positive)
        return out_negative, out_positive


class SO2EdgeFrameAttentionBlock(nn.Module):
    """Equiformer-style edge-frame SO(2) attention with a gated value path."""

    def __init__(
        self,
        *,
        irreps: o3.Irreps,
        scalar_dim: int,
        radial_dim: int,
        radial_hidden_dim: int,
        heads: int = 4,
        drop_path: float = 0.0,
        layer_scale_init: float = 0.1,
        attention_dropout: float = 0.0,
        radial_amplitude: str = "none",
        parity_safe: bool = False,
        smooth_attention: bool = False,
        mmax: int | None = None,
        scalar_aggregation: str = "softmax",
        scalar_edge_gate: bool = False,
        joint_norm: bool = False,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(attention_dropout)) or not 0.0 <= float(attention_dropout) < 1.0:
            raise ValueError("attention_dropout must lie in [0, 1)")
        if radial_dim <= 0 or radial_hidden_dim <= 0:
            raise ValueError("radial_dim and radial_hidden_dim must be positive")
        if irreps[0].ir.l != 0 or irreps[0].mul != scalar_dim:
            raise ValueError("irreps must start with the scalar_dim x0e block")
        degrees = [ir.l for _, ir in irreps][1:]
        channels = {mul for mul, ir in irreps if ir.l > 0}
        if degrees != list(range(1, len(degrees) + 1)) or len(channels) != 1:
            raise ValueError("irreps must be H x0e + C x1o + C x2e + ... with one C")
        if heads <= 0:
            raise ValueError("heads must be positive")
        if not math.isfinite(float(drop_path)) or not 0.0 <= float(drop_path) < 1.0:
            raise ValueError("drop_path must lie in [0, 1)")
        self.irreps = irreps
        self.scalar_dim = int(scalar_dim)
        self.channels = int(next(iter(channels))) if channels else 0
        self.lmax = len(degrees)
        self.heads = int(heads)
        self.drop_path = float(drop_path)
        self.attention_dropout = float(attention_dropout)
        self.mmax = self.lmax if mmax is None else int(mmax)
        if isinstance(mmax, bool) or self.mmax < 0 or self.mmax > self.lmax:
            raise ValueError("mmax must lie between zero and lmax")
        C, L, H = self.channels, self.lmax, self.scalar_dim
        if (H + C * L) % self.heads:
            raise ValueError("scalar_dim + channels * lmax must be divisible by heads")

        if scalar_aggregation not in {"softmax", "sum"}:
            raise ValueError("scalar_aggregation must be softmax or sum")
        self.scalar_aggregation = scalar_aggregation
        self.scalar_edge_gate = bool(scalar_edge_gate)
        # Plain sum lets the scalar channel see coordination number, which the softmax
        # convex combination cannot: duplicating every incoming edge leaves a softmax
        # aggregate bit-identical (measured: 2.2e-16) but doubles a sum.  ReciNet follows
        # its sum with BatchNorm (models/recinet.py:57,77), NOT LayerNorm -- BatchNorm
        # normalises per channel across the batch and so preserves the per-crystal
        # magnitude that carries the degree, while LayerNorm would divide it straight out
        # again.
        self.scalar_sum_norm = nn.BatchNorm1d(self.scalar_dim) if scalar_aggregation == "sum" else None

        self.norm = IrrepsRMSNorm(irreps, joint=joint_norm)
        self.radial_norm = nn.LayerNorm(radial_dim)
        # ``radial_norm`` is invariant to positive scaling, and every distance-dependent
        # factor the Bessel basis carries -- sqrt(2/rc), 1/r and the cutoff envelope -- is
        # common across the radial channel axis, so all of them cancel exactly (measured:
        # max|LN(Bessel(r)) - LN(sin(n pi r/rc))| = 6.7e-16, and ||LN(Bessel(r))|| is
        # 11.31371 at every r while ||Bessel(r)|| spans 4.54 to 3e-5).  Distance magnitude
        # therefore never reaches the attention logits, the equivariant gates, the zonal
        # values or m_modulation; the envelope survives only as one multiply on the
        # assembled message.  ``radial_amplitude='log'`` puts it back, through a
        # zero-initialised projection so the model starts bit-identical to 'none'.
        self.radial_amplitude = str(radial_amplitude)
        if self.radial_amplitude not in {"none", "log"}:
            raise ValueError("radial_amplitude must be 'none' or 'log'")
        self.radial_amp_in = None
        if self.radial_amplitude == "log":
            self.radial_amp_in = nn.Linear(2, radial_hidden_dim, bias=False)
            nn.init.zeros_(self.radial_amp_in.weight)
        self.radial_in = nn.Linear(radial_dim, radial_hidden_dim)
        self.source_in = nn.Linear(H, radial_hidden_dim, bias=False)
        self.target_in = nn.Linear(H, radial_hidden_dim, bias=False)
        # m = 0: both endpoints' scalars, both endpoints' zonal components, edge kernel
        m0_in = 2 * (H + C * L) + radial_hidden_dim
        m0_hidden = H + C * L
        self.m0_hidden = nn.Linear(m0_in, m0_hidden)
        # outputs: value scalars (H), gates (C*L), zonal values (C*L), attention logits (heads)
        # ReciNet puts a sigmoid gate on every edge's scalar message (recinet.py:82-83);
        # our value_scalars only ever pass through SiLU, so the extra H outputs give the
        # same per-edge selectivity when the flag is on.
        self.parity_safe = bool(parity_safe)
        self.smooth_attention = bool(smooth_attention)
        self.m0_out = nn.Linear(m0_hidden, H + 2 * C * L + (H if self.scalar_edge_gate else 0))
        self.alpha_out = nn.Linear(m0_hidden, self.heads)
        # m > 0: pairs from both endpoints for every degree l >= m
        self.m_linear = nn.ModuleList(
            [
                _ComplexLinear(2 * C * (L - m + 1), C * (L - m + 1), parity_safe=self.parity_safe)
                for m in range(1, self.mmax + 1)
            ]
        )
        # per-edge channel modulation of the m > 0 inputs from the invariant kernel
        self.m_modulation = nn.Linear(
            radial_hidden_dim,
            max(1, sum(2 * C * (L - m + 1) for m in range(1, self.mmax + 1))),
        )
        self.post = o3.Linear(irreps, irreps)
        self.layer_scale = nn.Parameter(torch.full((irreps.num_irreps,), float(layer_scale_init)))
        self.register_buffer("_slot_index", _component_slot_index(irreps), persistent=False)
        head_index: list[int] = []
        slot = 0
        for mul, ir in irreps:
            for _ in range(mul):
                head_index.extend([slot % self.heads] * ir.dim)
                slot += 1
        self.register_buffer("_head_index", torch.tensor(head_index, dtype=torch.long), persistent=False)

    def _blocks(self, features: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        scalars = features[:, : self.scalar_dim]
        blocks = []
        offset = self.scalar_dim
        for degree in range(1, self.lmax + 1):
            width = self.channels * (2 * degree + 1)
            blocks.append(
                features[:, offset : offset + width].reshape(-1, self.channels, 2 * degree + 1)
            )
            offset += width
        return scalars, blocks

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        radial_features: torch.Tensor,
        edge_envelope: torch.Tensor,
        wigner: list[torch.Tensor],
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_nodes = node_features.shape[0]
        normalized = self.norm(node_features)
        source, target = edge_index.long()
        if source.numel() == 0:
            return node_features
        if len(wigner) != self.lmax:
            raise ValueError("wigner must contain one matrix stack per degree")
        scalars, blocks = self._blocks(normalized)
        C, L, H = self.channels, self.lmax, self.scalar_dim
        radial_kernel = self.radial_in(self.radial_norm(radial_features))
        if self.radial_amp_in is not None:
            # log of the row RMS recovers the magnitude the LayerNorm divided out; the
            # +8/4 affine is a fixed constant, not a learned or batch statistic, so this
            # arm stays free of any normalisation confound.
            rms = radial_features.square().mean(-1, keepdim=True).clamp_min(1e-30).sqrt()
            amplitude = torch.cat([(torch.log(rms) + 8.0) / 4.0, edge_envelope.unsqueeze(-1)], dim=-1)
            radial_kernel = radial_kernel + self.radial_amp_in(amplitude.to(radial_kernel.dtype))
        kernel_hidden = F.silu(
            radial_kernel + self.source_in(scalars[source]) + self.target_in(scalars[target])
        )
        # Rotate both endpoints into the edge frame: x_frame = x_global @ D.  The zonal (m = 0)
        # component sits at index l inside each degree block.  When mmax is 0 that column is the
        # only one anything downstream reads, so contract against D's zonal column alone instead
        # of materializing all 2l+1 columns -- a matrix-vector product in place of a 9x9
        # matrix-matrix one at l = 4, over exactly the same summands.
        if self.mmax:
            frame_source = [
                torch.einsum("ecm,emk->eck", block[source], D) for block, D in zip(blocks, wigner)
            ]
            frame_target = [
                torch.einsum("ecm,emk->eck", block[target], D) for block, D in zip(blocks, wigner)
            ]
            zonal = [
                torch.cat([fs[:, :, degree] for degree, fs in enumerate(frame_source, start=1)], dim=-1),
                torch.cat([ft[:, :, degree] for degree, ft in enumerate(frame_target, start=1)], dim=-1),
            ]
        else:
            frame_source, frame_target = [], []
            zonal = [
                torch.cat(
                    [
                        torch.einsum("ecm,em->ec", block[endpoint], D[:, :, degree])
                        for degree, (block, D) in enumerate(zip(blocks, wigner), start=1)
                    ],
                    dim=-1,
                )
                for endpoint in (source, target)
            ]
        m0_input = torch.cat(
            [scalars[source], zonal[0], scalars[target], zonal[1], kernel_hidden], dim=-1
        )
        m0_hidden = F.silu(self.m0_hidden(m0_input))
        m0_output = self.m0_out(m0_hidden)
        value_scalars = F.silu(m0_output[:, :H])
        gates = torch.sigmoid(m0_output[:, H : H + C * L]).reshape(-1, L, C)
        zonal_values = m0_output[:, H + C * L : H + 2 * C * L].reshape(-1, L, C)
        if self.scalar_edge_gate:
            value_scalars = value_scalars * torch.sigmoid(m0_output[:, H + 2 * C * L :])
        logits = self.alpha_out(F.leaky_relu(m0_hidden, 0.2))
        # m > 0 paths
        out_pairs: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        modulation = (
            torch.split(
                torch.sigmoid(self.m_modulation(kernel_hidden)) * 2.0,
                [2 * C * (L - m + 1) for m in range(1, self.mmax + 1)],
                dim=-1,
            )
            if self.mmax
            else ()
        )
        for m in range(1, self.mmax + 1):
            negatives = []
            positives = []
            for frame in (frame_source, frame_target):
                for degree in range(m, L + 1):
                    block = frame[degree - 1]
                    negatives.append(block[:, :, degree - m])
                    positives.append(block[:, :, degree + m])
            negative = torch.cat(negatives, dim=-1) * modulation[m - 1]
            positive = torch.cat(positives, dim=-1) * modulation[m - 1]
            out_negative, out_positive = self.m_linear[m - 1](negative, positive)
            for index, degree in enumerate(range(m, L + 1)):
                out_pairs[(degree, m)] = (
                    out_negative[:, index * C : (index + 1) * C],
                    out_positive[:, index * C : (index + 1) * C],
                )
        # Assemble gated frame values and rotate back.  With mmax = 0 every |m| > 0 component is
        # exactly zero, so the (2l+1)-way contraction against D collapses to an outer product with
        # D's zonal column -- the same arithmetic without the zero fill, the stack, or the wide
        # contraction.
        global_blocks = []
        if not self.mmax:
            for degree in range(1, L + 1):
                value = zonal_values[:, degree - 1] * gates[:, degree - 1]
                column = wigner[degree - 1][:, :, degree]
                global_blocks.append(
                    (value.unsqueeze(-1) * column.unsqueeze(1)).reshape(-1, C * (2 * degree + 1))
                )
        for degree in range(1, L + 1) if self.mmax else ():
            components = [None] * (2 * degree + 1)
            components[degree] = zonal_values[:, degree - 1]
            for m in range(1, degree + 1):
                if m > self.mmax:
                    # truncated |m| > mmax components carry no message
                    components[degree - m] = torch.zeros_like(components[degree])
                    components[degree + m] = components[degree - m]
                    continue
                negative, positive = out_pairs[(degree, m)]
                components[degree - m] = negative
                components[degree + m] = positive
            frame_value = torch.stack(components, dim=-1) * gates[:, degree - 1].unsqueeze(-1)
            global_blocks.append(
                torch.einsum("eck,emk->ecm", frame_value, wigner[degree - 1]).reshape(
                    -1, C * (2 * degree + 1)
                )
            )
        messages = torch.cat([value_scalars, *global_blocks], dim=-1) * edge_envelope.unsqueeze(-1)
        if self.smooth_attention:
            # The envelope multiplies the message AFTER the softmax has normalised over
            # neighbours, and the logits see distance only through the radial LayerNorm,
            # which deletes its magnitude -- so nothing stops attention from weighting an
            # edge that is about to leave the cutoff, and the prediction is then
            # discontinuous in atomic position.  A discontinuous function can fit any
            # finite training set exactly, with the discontinuities between training
            # points, which costs validation without touching train loss.  Adding
            # log(env) here puts the envelope in the softmax DENOMINATOR too, giving
            # env(r_ij) exp(z_ij) / sum_k env(r_ik) exp(z_ik).
            logits = logits + torch.log(edge_envelope.clamp_min(1e-30)).unsqueeze(-1).to(logits.dtype)
        weights = segment_softmax(logits, target, num_nodes=num_nodes)
        if self.training and self.attention_dropout > 0.0:
            weights = F.dropout(weights, self.attention_dropout, training=True)
        if self.scalar_aggregation == "sum":
            # Scalars aggregate by raw sum so degree survives; the l > 0 blocks keep the
            # softmax, which is the part that carries the geometry and whose equivariance
            # the normalised combination does not disturb.
            scalar_agg = scatter(messages[:, :H], target, dim=0, dim_size=num_nodes, reduce="sum")
            scalar_agg = self.scalar_sum_norm(scalar_agg)
            rest = messages[:, H:] * weights[:, self._head_index[H:]]
            aggregate = torch.cat(
                [scalar_agg, scatter(rest, target, dim=0, dim_size=num_nodes, reduce="sum")],
                dim=-1,
            )
        else:
            aggregate = scatter(
                messages * weights[:, self._head_index],
                target,
                dim=0,
                dim_size=num_nodes,
                reduce="sum",
            )
        update = self.post(aggregate) * self.layer_scale[self._slot_index]
        if self.training and self.drop_path > 0.0:
            if batch is None:
                raise ValueError("drop_path requires the node batch vector")
            num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
            keep = (
                torch.rand(num_graphs, device=update.device, dtype=update.dtype) >= self.drop_path
            ).to(update.dtype) / (1.0 - self.drop_path)
            update = update * keep[batch].unsqueeze(-1)
        return node_features + update


__all__ = ["S2GridFeedForward", "SO2EdgeFrameAttentionBlock", "edge_frame_wigner"]


class S2GridFeedForward(nn.Module):
    """Pointwise nonlinearity on the sphere (Equiformer-style S2 FFN).

    Node irreps are projected onto an ``(res, res)`` spherical grid, a small
    MLP mixes channels at every grid point, and the signal is projected back
    to ``l <= lmax``.  Because the pointwise nonlinearity creates frequencies
    above ``lmax`` that are truncated, this block is only approximately
    equivariant; the error shrinks with ``res`` (about 3e-3 at ``res=18`` for
    ``lmax=4``).  It is opt-in and never used by the exactly equivariant
    default configuration.
    """

    def __init__(
        self,
        irreps: o3.Irreps,
        *,
        scalar_dim: int,
        resolution: int,
        hidden_multiplier: int = 2,
        layer_scale_init: float = 0.1,
        joint_norm: bool = False,
    ) -> None:
        super().__init__()
        degrees = [ir.l for _, ir in irreps][1:]
        channels = {mul for mul, ir in irreps if ir.l > 0}
        if degrees != list(range(1, len(degrees) + 1)) or len(channels) != 1:
            raise ValueError("irreps must be H x0e + C x1o + C x2e + ... with one C")
        if resolution < 2 * (len(degrees) + 1):
            raise ValueError("resolution must be at least 2 * (lmax + 1)")
        self.irreps = irreps
        self.scalar_dim = int(scalar_dim)
        self.channels = int(next(iter(channels)))
        self.lmax = len(degrees)
        C, H, L = self.channels, self.scalar_dim, self.lmax
        # joint_norm was passed to the attention block and the self-product but never
        # here, so this one site kept per-degree normalisation while the rest of the
        # model used the joint form that measured -4.3%.  Per-degree flattens a real
        # 9.5-13.3x per-degree mean-square spread right before the S2 projection.
        self.norm = IrrepsRMSNorm(irreps, joint=joint_norm)
        self.scalar_in = nn.Linear(H, C)
        self.scalar_out = nn.Linear(C, H)
        self.to_grid = o3.ToS2Grid(L, (resolution, resolution), normalization="component")
        self.from_grid = o3.FromS2Grid((resolution, resolution), L, normalization="component")
        self.mlp = nn.Sequential(
            nn.Linear(C, hidden_multiplier * C),
            nn.SiLU(),
            nn.Linear(hidden_multiplier * C, C),
        )
        self.layer_scale = nn.Parameter(torch.full((irreps.num_irreps,), float(layer_scale_init)))
        self.register_buffer("_slot_index", _component_slot_index(irreps), persistent=False)

    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(node_features)
        C, H, L = self.channels, self.scalar_dim, self.lmax
        scalars = self.scalar_in(normalized[:, :H])
        blocks = [scalars.unsqueeze(-1)]
        offset = H
        for degree in range(1, L + 1):
            width = C * (2 * degree + 1)
            blocks.append(normalized[:, offset : offset + width].reshape(-1, C, 2 * degree + 1))
            offset += width
        signal = torch.cat(blocks, dim=-1)  # (N, C, (L+1)^2) in e3nn SH order
        grid = self.to_grid(signal)  # (N, C, res, res)
        grid = self.mlp(grid.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        signal = self.from_grid(grid)  # (N, C, (L+1)^2)
        parts = [self.scalar_out(signal[:, :, 0])]
        for degree in range(1, L + 1):
            parts.append(
                signal[:, :, degree * degree : (degree + 1) ** 2].reshape(-1, C * (2 * degree + 1))
            )
        update = torch.cat(parts, dim=-1) * self.layer_scale[self._slot_index]
        return node_features + update
