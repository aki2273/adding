import math

import torch
from torch import nn
from torch.nn import functional as F

from graph import build_forward_knn_graph


def _make_anchor_positions(n: int, x_value: float, cube_size: float) -> torch.Tensor:
    grid = int(math.ceil(math.sqrt(n)))
    ys = torch.linspace(0.0, cube_size, grid)
    zs = torch.linspace(0.0, cube_size, grid)
    coords = []
    for y in ys:
        for z in zs:
            coords.append([x_value, y.item(), z.item()])
    coords = coords[:n]
    return torch.tensor(coords, dtype=torch.float32)


class SpatialGraphNet(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        output_dim: int,
        k: int,
        cube_size: float = 10.0,
        radius: float = 0.0,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.cube_size = cube_size
        self.radius = radius
        self.k = max(1, min(k, hidden_dim))

        self.embed_x = nn.Embedding(vocab_size, embed_dim)
        self.embed_y = nn.Embedding(vocab_size, embed_dim)

        input_dim = embed_dim * 2
        self.W_in = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.W_out = nn.Parameter(torch.empty(hidden_dim, output_dim))
        self.b_hidden = nn.Parameter(torch.zeros(hidden_dim))
        self.b_out = nn.Parameter(torch.zeros(output_dim))

        self.pos_raw = nn.Parameter(torch.rand(hidden_dim, 3))
        self.gate_raw = nn.Parameter(torch.full((hidden_dim,), -0.5))
        self.A_hid = nn.Parameter(torch.empty(hidden_dim, self.k))

        input_pos = _make_anchor_positions(input_dim, 0.0, cube_size)
        output_pos = _make_anchor_positions(output_dim, cube_size, cube_size)
        self.register_buffer("input_pos", input_pos)
        self.register_buffer("output_pos", output_pos)

        self.register_buffer("neighbor_idx", torch.zeros(hidden_dim, self.k, dtype=torch.long))
        self.register_buffer("neighbor_mask", torch.zeros(hidden_dim, self.k, dtype=torch.bool))

        self.activation = activation
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.W_in)
        nn.init.xavier_uniform_(self.W_out)
        nn.init.uniform_(self.A_hid, -0.1, 0.1)
        nn.init.normal_(self.embed_x.weight, std=0.02)
        nn.init.normal_(self.embed_y.weight, std=0.02)

    def _positions(self) -> torch.Tensor:
        return self.cube_size * torch.sigmoid(self.pos_raw)

    def _gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_raw)

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "relu":
            return torch.relu(x)
        if self.activation == "gelu":
            return torch.nn.functional.gelu(x)
        return torch.tanh(x)

    def update_graph(self) -> None:
        with torch.no_grad():
            pos = self._positions()
            neighbor_idx, neighbor_mask = build_forward_knn_graph(
                pos, k=self.k, forward_only=True, radius=self.radius
            )
            self.neighbor_idx.copy_(neighbor_idx)
            self.neighbor_mask.copy_(neighbor_mask)

    def _hidden_message(self, hidden_act: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        hidden_src = hidden_act * gates
        src = hidden_src[:, self.neighbor_idx]
        mask = self.neighbor_mask[None, :, :].to(src.dtype)
        msg = (src * self.A_hid * mask).sum(dim=2)
        return msg

    def forward(self, x_idx: torch.Tensor, y_idx: torch.Tensor):
        emb_x = self.embed_x(x_idx)
        emb_y = self.embed_y(y_idx)
        inputs = torch.cat([emb_x, emb_y], dim=1)

        gates = self._gates()
        hidden_pre = inputs @ self.W_in + self.b_hidden
        hidden_act = self._activate(hidden_pre)
        msg = self._hidden_message(hidden_act, gates)
        hidden = self._activate(hidden_pre + msg) * gates
        out_logits = hidden @ self.W_out + self.b_out
        return out_logits, hidden, gates, self._positions()

    def regularizers(self) -> dict:
        gates = self._gates()
        pos = self._positions()

        W_in_eff = self.W_in * gates
        W_out_eff = self.W_out * gates[:, None]

        g_tgt = gates[:, None]
        g_src = gates[self.neighbor_idx]
        mask = self.neighbor_mask.to(self.A_hid.dtype)
        A_eff = self.A_hid * g_src * g_tgt * mask

        l_edge = W_in_eff.abs().sum() + W_out_eff.abs().sum() + A_eff.abs().sum()

        dist_in = torch.cdist(self.input_pos, pos)
        dist_out = torch.cdist(pos, self.output_pos)

        pos_tgt = pos[:, None, :]
        pos_src = pos[self.neighbor_idx]
        dist_hid = torch.norm(pos_tgt - pos_src, dim=2)

        wire = (W_in_eff.abs() * dist_in).sum()
        wire = wire + (W_out_eff.abs() * dist_out).sum()
        wire = wire + (A_eff.abs() * dist_hid).sum()

        depth = pos[:, 0]
        depth_src = depth[self.neighbor_idx]
        depth_dst = depth[:, None]
        back = (A_eff.abs() * F.softplus(depth_src - depth_dst)).sum()

        neuron_cost = gates.sum()

        # Position prior to prevent "clumping" collapse under wire-length penalties.
        # Encourage a roughly uniform spread inside the cube by matching mean/variance
        # (uniform on [0,L]: mean=L/2, var=L^2/12), weighted by gates.
        w = gates.clamp_min(1e-6)
        w_sum = w.sum()
        mean_xyz = (pos * w[:, None]).sum(dim=0) / w_sum
        var_xyz = (((pos - mean_xyz) ** 2) * w[:, None]).sum(dim=0) / w_sum
        target_mean = pos.new_full((3,), self.cube_size / 2.0)
        target_var = pos.new_full((3,), (self.cube_size**2) / 12.0)
        pos_prior = ((mean_xyz - target_mean) ** 2).sum() + ((var_xyz - target_var) ** 2).sum()

        return {
            "edge": l_edge,
            "wire": wire,
            "back": back,
            "neuron": neuron_cost,
            "pos_prior": pos_prior,
        }

    def active_neuron_count(self, gate_thresh: float) -> int:
        gates = self._gates()
        return int((gates > gate_thresh).sum().item())

    def active_edge_count(self, edge_thresh: float) -> int:
        gates = self._gates()
        W_in_eff = (self.W_in * gates).abs()
        W_out_eff = (self.W_out * gates[:, None]).abs()
        g_tgt = gates[:, None]
        g_src = gates[self.neighbor_idx]
        mask = self.neighbor_mask
        A_eff = (self.A_hid * g_src * g_tgt).abs() * mask
        count = (W_in_eff > edge_thresh).sum()
        count += (W_out_eff > edge_thresh).sum()
        count += (A_eff > edge_thresh).sum()
        return int(count.item())

    def average_wire_length(self, edge_thresh: float) -> float:
        with torch.no_grad():
            gates = self._gates()
            pos = self._positions()

            W_in_eff = (self.W_in * gates).abs()
            W_out_eff = (self.W_out * gates[:, None]).abs()
            g_tgt = gates[:, None]
            g_src = gates[self.neighbor_idx]
            mask = self.neighbor_mask
            A_eff = (self.A_hid * g_src * g_tgt).abs() * mask

            dist_in = torch.cdist(self.input_pos, pos)
            dist_out = torch.cdist(pos, self.output_pos)
            pos_tgt = pos[:, None, :]
            pos_src = pos[self.neighbor_idx]
            dist_hid = torch.norm(pos_tgt - pos_src, dim=2)

            total_len = torch.tensor(0.0, device=pos.device)
            total_count = torch.tensor(0.0, device=pos.device)

            mask_in = W_in_eff > edge_thresh
            mask_out = W_out_eff > edge_thresh
            mask_hid = A_eff > edge_thresh

            total_len += (dist_in * mask_in).sum()
            total_len += (dist_out * mask_out).sum()
            total_len += (dist_hid * mask_hid).sum()

            total_count += mask_in.sum()
            total_count += mask_out.sum()
            total_count += mask_hid.sum()

            if total_count.item() == 0:
                return 0.0
            return (total_len / total_count).item()

    def depth_stats(self) -> tuple[float, float]:
        with torch.no_grad():
            depth = self._positions()[:, 0]
            gates = self._gates()
            total = gates.sum()
            if total.item() == 0:
                return 0.0, 0.0
            mean = (depth * gates).sum() / total
            var = (gates * (depth - mean) ** 2).sum() / total
            return mean.item(), var.item()

    def edge_weight_values(self) -> torch.Tensor:
        gates = self._gates()
        W_in_eff = (self.W_in * gates).abs().flatten()
        W_out_eff = (self.W_out * gates[:, None]).abs().flatten()
        g_tgt = gates[:, None]
        g_src = gates[self.neighbor_idx]
        mask = self.neighbor_mask
        A_eff = (self.A_hid * g_src * g_tgt).abs() * mask
        return torch.cat([W_in_eff, W_out_eff, A_eff.flatten()], dim=0)

    def prune(self, gate_thresh: float, edge_thresh: float) -> None:
        with torch.no_grad():
            gates = self._gates()
            prune_nodes = gates < gate_thresh
            if prune_nodes.any():
                self.gate_raw[prune_nodes] = -10.0
                self.W_in[:, prune_nodes] = 0.0
                self.W_out[prune_nodes, :] = 0.0
                self.A_hid[prune_nodes, :] = 0.0
                pruned_src = prune_nodes[self.neighbor_idx]
                self.A_hid[pruned_src] = 0.0

            self.W_in[self.W_in.abs() < edge_thresh] = 0.0
            self.W_out[self.W_out.abs() < edge_thresh] = 0.0
            self.A_hid[self.A_hid.abs() < edge_thresh] = 0.0
