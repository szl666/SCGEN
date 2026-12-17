"""CGTNet-XG graph encoder for CIVAE. See NOTICE.md for attribution."""

import json
from pathlib import Path

import torch
from e3nn import o3
from torch import nn
from torch_geometric.utils import scatter

from .attention import S2GridFeedForward, SO2EdgeFrameAttentionBlock, edge_frame_wigner
from .geometry import edge_geometry
from .layers import InvariantFold, InverseDistanceGaussianBasis, QuadraticSelfInteraction, node_irreps


class CrystalGraph(nn.Module):
    """Four equivariant message-passing layers on the periodic neighbor graph."""

    def __init__(self):
        super().__init__()
        features = json.loads(Path(__file__).with_name("elements.json").read_text())["table"]
        self.register_buffer(
            "xg_element_table", torch.tensor(features, dtype=torch.float32), persistent=False
        )
        self.element_embedding = nn.Embedding(119, 256, padding_idx=0)
        self.xg_element_linear = nn.Linear(92, 256)
        self.radial = InverseDistanceGaussianBasis(num_radial=128, cutoff=6.0, r_min=0.6, width=8.0)
        self.xg_seed_weight = nn.Parameter(torch.full((2, 64), 0.1))
        irreps = node_irreps(256, 64, 2)
        self.harmonics = o3.Irreps.spherical_harmonics(2)
        self.xg_blocks = nn.ModuleList(
            SO2EdgeFrameAttentionBlock(
                irreps=irreps,
                scalar_dim=256,
                radial_dim=128,
                radial_hidden_dim=64,
                heads=8,
                drop_path=0.1,
                layer_scale_init=0.1,
                attention_dropout=0.1,
                mmax=2,
                joint_norm=True,
                scalar_aggregation="sum",
            )
            for _ in range(4)
        )
        self.xg_self_products = nn.ModuleList(
            QuadraticSelfInteraction(irreps, layer_scale_init=0.1, joint_norm=True) for _ in range(4)
        )
        self.xg_s2_ffns = nn.ModuleList(
            S2GridFeedForward(
                irreps, scalar_dim=256, resolution=18, layer_scale_init=0.1, joint_norm=True
            )
            for _ in range(4)
        )
        self.xg_fold = InvariantFold(irreps=irreps, scalar_dim=256, fold_scale_init=0.1)
        self.xg_jk_norm = nn.LayerNorm(256)
        self.xg_jk_linear = nn.Linear(256, 256)
        self.xg_jk_scale = nn.Parameter(torch.zeros(256))

    def forward(self, data):
        g = edge_geometry(data.frac_coords, data.cell, data.edge_index, data.cell_offsets, data.batch)
        z = data.atom_types
        scalar = self.element_embedding(z) + self.xg_element_linear(self.xg_element_table[z])
        radial = self.radial(g.distance)
        envelope = self.radial.envelope(g.distance)
        rotations = edge_frame_wigner(g.unit_vec, 2)
        harmonics = o3.spherical_harmonics(
            self.harmonics, g.unit_vec, normalize=True, normalization="component"
        )
        seed = scatter(
            harmonics * envelope[:, None], g.edge_index[1], dim=0, dim_size=len(z), reduce="mean"
        )
        features = [scalar]
        for w, block in zip(self.xg_seed_weight, (seed[:, 1:4], seed[:, 4:]), strict=True):
            features.append((block[:, None, :] * w[None, :, None]).flatten(1))
        h = torch.cat(features, dim=1)
        layers = []
        for attention, product, ff in zip(
            self.xg_blocks, self.xg_self_products, self.xg_s2_ffns, strict=True
        ):
            h = ff(product(attention(h, g.edge_index, radial, envelope, rotations, data.batch)))
            layers.append(h[:, :256])
        return self.xg_fold(h) + self.xg_jk_scale * self.xg_jk_linear(
            self.xg_jk_norm(torch.stack(layers).mean(0))
        )


class CGTEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = CrystalGraph()
        self.proj = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256))

    def forward(self, data):
        nodes = self.net(data)
        return self.proj(scatter(nodes, data.batch, dim=0, dim_size=len(data.sg), reduce="mean"))
