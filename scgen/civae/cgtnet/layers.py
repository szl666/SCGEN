# Adapted from the MateriaViva CGTNet-XG encoder under CC BY-NC 4.0. See NOTICE.md.
from __future__ import annotations

import math

import torch
from e3nn import o3
from torch import nn


class RMSNorm(nn.Module):
    """Small compatibility RMSNorm for the repository's pinned PyTorch."""

    def __init__(self, dimension: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        self.dimension = dimension
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(self.dimension))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != self.dimension:
            raise ValueError("RMSNorm received the wrong feature dimension")
        inverse_rms = torch.rsqrt(features.square().mean(dim=-1, keepdim=True) + self.eps)
        return features * inverse_rms * self.weight


def _parity(degree: int) -> str:
    return "e" if degree % 2 == 0 else "o"


def node_irreps(scalar_dim: int, channels: int, lmax: int) -> o3.Irreps:
    """Return ``scalar_dim x0e`` followed by ``channels`` copies of ``l=1..lmax``.

    Natural parity ``(-1)^l`` is used so that all channels transform like the
    spherical harmonics of physical edge vectors under the full ``O(3)`` group.
    """

    if scalar_dim <= 0 or channels <= 0:
        raise ValueError("scalar_dim and channels must be positive")
    if lmax < 1:
        raise ValueError("lmax must be at least one")
    parts = [f"{scalar_dim}x0e"]
    for degree in range(1, lmax + 1):
        parts.append(f"{channels}x{degree}{_parity(degree)}")
    return o3.Irreps("+".join(parts))


def _component_slot_index(irreps: o3.Irreps) -> torch.Tensor:
    """Map each packed component to its ``(irrep, channel)`` slot."""

    slots: list[int] = []
    slot = 0
    for mul, ir in irreps:
        for _ in range(mul):
            slots.extend([slot] * ir.dim)
            slot += 1
    return torch.tensor(slots, dtype=torch.long)


class IrrepsRMSNorm(RMSNorm):
    """Separable RMS normalization with one learned scale per irrep channel.

    Scalars are normalized over all scalar channels of a node.  Each ``l>0``
    block is normalized by the RMS of its full ``(channel, m)`` tensor so the
    operation commutes with rotations and reflections.
    """

    def __init__(self, irreps: o3.Irreps, *, eps: float = 1e-6, joint: bool = False) -> None:
        RMSNorm.__init__(self, irreps.num_irreps, eps=eps)
        self.irreps = irreps
        # ``joint`` normalizes every l>0 component of a node by one shared RMS
        # (Equiformer's layer_norm_sh style) so relative amplitudes between
        # degrees survive; scalars are always normalized on their own.
        self.joint = bool(joint)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[-1] != self.irreps.dim:
            raise ValueError("IrrepsRMSNorm received the wrong feature dimension")
        outputs: list[torch.Tensor] = []
        offset = 0
        weight_offset = 0
        joint_inverse_rms: torch.Tensor | None = None
        if self.joint:
            scalar_width = self.irreps[0].mul * self.irreps[0].ir.dim
            if self.irreps[0].ir.l != 0:
                raise ValueError("joint normalization expects scalars first")
            non_scalar = features[:, scalar_width:]
            if non_scalar.shape[1]:
                joint_inverse_rms = torch.rsqrt(
                    non_scalar.square().mean(dim=1, keepdim=True) + self.eps
                ).unsqueeze(-1)
        for mul, ir in self.irreps:
            width = mul * ir.dim
            block = features[:, offset : offset + width].reshape(-1, mul, ir.dim)
            if ir.l > 0 and joint_inverse_rms is not None:
                inverse_rms = joint_inverse_rms
            else:
                inverse_rms = torch.rsqrt(block.square().mean(dim=(1, 2), keepdim=True) + self.eps)
            scale = self.weight[weight_offset : weight_offset + mul].view(1, mul, 1)
            outputs.append((block * inverse_rms * scale).reshape(-1, width))
            offset += width
            weight_offset += mul
        return torch.cat(outputs, dim=-1)


class QuadraticSelfInteraction(nn.Module):
    """Channel-wise ``x (x) x`` product raising the body order of node states.

    Every ``uuu`` Clebsch-Gordan path from the node irreps with itself back
    into the node irreps carries one learned weight per channel.  The product
    is exactly ``O(3)``-equivariant and lets ``l>0`` channels interact with
    each other beyond scalar gating.  Its output is projected and added to the
    node state through a zero-safe layer scale.
    """

    def __init__(
        self, irreps: o3.Irreps, *, layer_scale_init: float = 0.1, joint_norm: bool = False
    ) -> None:
        super().__init__()
        target = {ir for _, ir in irreps}
        instructions: list[tuple[int, int, int, str, bool]] = []
        mid: list[tuple[int, o3.Irrep]] = []
        for i, (mul_i, ir_i) in enumerate(irreps):
            for j, (mul_j, ir_j) in enumerate(irreps):
                if j < i or mul_i != mul_j:
                    continue
                for ir_out in ir_i * ir_j:
                    if ir_out in target:
                        instructions.append((i, j, len(mid), "uuu", True))
                        mid.append((mul_i, ir_out))
        irreps_mid = o3.Irreps(mid)
        irreps_mid, permutation, _ = irreps_mid.sort()
        instructions = [(i, j, permutation[k], mode, train) for i, j, k, mode, train in instructions]
        self.irreps = irreps
        self.norm = IrrepsRMSNorm(irreps, joint=joint_norm)
        self.product = o3.TensorProduct(
            irreps, irreps, irreps_mid, instructions, shared_weights=True, internal_weights=True
        )
        self.linear_out = o3.Linear(irreps_mid, irreps)
        self.layer_scale = nn.Parameter(torch.full((irreps.num_irreps,), float(layer_scale_init)))
        self.register_buffer("_slot_index", _component_slot_index(irreps), persistent=False)

    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(node_features)
        update = self.linear_out(self.product(normalized, normalized))
        return node_features + update * self.layer_scale[self._slot_index]


class InvariantFold(nn.Module):
    """Fold the norms of every ``l>0`` channel back into the scalar state."""

    def __init__(
        self,
        *,
        irreps: o3.Irreps,
        scalar_dim: int,
        fold_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(fold_scale_init)) or fold_scale_init < 0:
            raise ValueError("fold_scale_init must be finite and non-negative")
        self.irreps = irreps
        self.scalar_dim = int(scalar_dim)
        invariant_dim = sum(mul for mul, ir in irreps if ir.l > 0)
        if invariant_dim <= 0:
            raise ValueError("InvariantFold needs at least one l>0 channel")
        self.invariant_dim = int(invariant_dim)
        self.norm = nn.LayerNorm(self.invariant_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.invariant_dim, self.scalar_dim),
            nn.SiLU(),
            nn.Linear(self.scalar_dim, self.scalar_dim),
        )
        self.fold_scale = nn.Parameter(torch.full((self.scalar_dim,), float(fold_scale_init)))

    def invariants(self, node_features: torch.Tensor) -> torch.Tensor:
        norms: list[torch.Tensor] = []
        offset = 0
        for mul, ir in self.irreps:
            width = mul * ir.dim
            if ir.l > 0:
                block = node_features[:, offset : offset + width].reshape(-1, mul, ir.dim)
                norms.append(torch.sqrt(block.square().sum(dim=-1) + 1e-12))
            offset += width
        return torch.cat(norms, dim=-1)

    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        scalars = node_features[:, : self.scalar_dim]
        invariants = self.invariants(node_features)
        return scalars + self.fold_scale * self.mlp(self.norm(invariants))


class C3Envelope(nn.Module):
    """Compact seventh-order cutoff with zero derivatives through order three."""

    def __init__(self, cutoff: float) -> None:
        super().__init__()
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        self.cutoff = float(cutoff)

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        if not distance.is_floating_point():
            raise ValueError("distance must be floating point")
        # The expanded seventh-order polynomial suffers catastrophic
        # cancellation in bf16 near the cutoff.  This exactly equivalent
        # factorization is manifestly non-negative and is evaluated in at
        # least fp32 before returning to the caller's dtype.
        compute_dtype = torch.float64 if distance.dtype == torch.float64 else torch.float32
        x = distance.to(dtype=compute_dtype) / self.cutoff
        one_minus_x = 1.0 - x
        polynomial = one_minus_x.pow(4) * (1.0 + 4.0 * x + 10.0 * x.square() + 20.0 * x.pow(3))
        output = torch.where((x >= 0) & (x < 1), polynomial, torch.zeros_like(x))
        return output.to(dtype=distance.dtype)


class InverseDistanceGaussianBasis(nn.Module):
    """Gaussians evenly spaced in -0.75/r, the radial coordinate ReciNet uses.

    Measured on 705,830 real edges from the production cache, as the participation ratio of
    the Gram eigenvalues -- how many independent directions the basis actually spans over
    the distances we see:

        LN(Bessel-128, rc=6)  ours      51.75
        RBF(-4, 4, 256) on -0.75/r      4.10   (ReciNet)
        this basis, width 1.0 / 2.0 / 4.0    12.45 / 6.50 / 3.73

    Same parameter count, same edges, an order of magnitude smaller radial hypothesis class.
    That is the point: at equal training loss our validation error is 19% worse, and part of
    how we reach that fit is a route ReciNet structurally cannot take.

    ``num_radial``, ``cutoff`` and ``envelope`` are kept so every existing call site is
    untouched.  The envelope is deliberately NOT folded into the output here -- unlike
    ``BesselBasis`` -- because the block's radial LayerNorm would cancel it exactly anyway,
    and ``edge_envelope`` is recomputed separately for the multiply on the assembled message.


    ``r_min`` must track the corpus.  The centers span -0.75/r_min to -0.75/cutoff, so any
    center below the shortest real edge is a channel that outputs zero on every edge in the
    dataset.  Measured: at r_min=0.60 the shortest JARVIS edge (0.743 A) lands at center
    28/128, wasting 22% of the basis -- tolerable -- while the shortest matbench-phonons edge
    (0.973 A) lands at center 58/128, wasting **45%**.  Transferring r_min=0.60 from JARVIS
    to phonons gave a fold-0 test MAE of 58.06 against a 43.60 baseline.

    Effective DOF does NOT catch this: a channel that is identically zero contributes no
    eigenvalue, so the participation ratio looked healthy (3.15, near ReciNet's 4.10) while
    45% of the basis was dead.  Calibrate with ``calibrate_r_min`` on the corpus's own edge
    distribution instead of trusting the DOF number alone.
    """

    def __init__(
        self,
        num_radial: int,
        cutoff: float,
        *,
        r_min: float = 0.60,
        width: float = 2.0,
    ) -> None:
        super().__init__()
        if num_radial <= 0:
            raise ValueError("num_radial must be positive")
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        if not 0.0 < r_min < cutoff:
            raise ValueError("r_min must lie in (0, cutoff)")
        if not width > 0:
            raise ValueError("width must be positive")
        self.num_radial = int(num_radial)
        self.cutoff = float(cutoff)
        self.r_min = float(r_min)
        self.width = float(width)
        self.envelope = C3Envelope(cutoff)
        centers = torch.linspace(
            -0.75 / self.r_min, -0.75 / self.cutoff, self.num_radial, dtype=torch.float64
        )
        self.register_buffer("centers", centers, persistent=True)
        spacing = centers.diff().abs().mean() if self.num_radial > 1 else torch.tensor(1.0)
        self.register_buffer("inverse_width", 1.0 / (spacing * self.width), persistent=True)

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        if not distance.is_floating_point():
            raise ValueError("distance must be floating point")
        centers = self.centers.to(device=distance.device, dtype=distance.dtype)
        gamma = self.inverse_width.to(device=distance.device, dtype=distance.dtype)
        warped = (-0.75 / distance.clamp_min(1e-6)).unsqueeze(-1)
        return torch.exp(-((gamma * (warped - centers)) ** 2))
