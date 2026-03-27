"""
TensorBoard-first visualization helpers.

This project intentionally avoids saving PNGs/plots to disk. Instead, we log raw
datapoints (scalars/histograms/embeddings/meshes) to TensorBoard.

`depth_bin_representations` implements the "virtual layer snapshots" described
in the spec: neurons are binned by depth (x-coordinate), then each sample gets a
pooled scalar per bin (gate-weighted mean activation).
"""

import torch


def _depth_bins(positions: torch.Tensor, bins: int, cube_size: float) -> torch.Tensor:
    depth = positions[:, 0].contiguous()
    edges = torch.linspace(0.0, cube_size, bins + 1, device=depth.device)
    bin_idx = torch.bucketize(depth, edges, right=False) - 1
    return bin_idx.clamp(0, bins - 1)


def depth_bin_representations(hidden, gates, positions, bins: int, cube_size: float):
    """
    Args:
        hidden: (B, N) hidden activations per candidate neuron.
        gates: (N,) neuron gates in [0,1].
        positions: (N,3) neuron positions in the cube.

    Returns:
        reps_by_bin: list of tensors, each (B, N_b) activations for neurons in bin b.
        pooled: (B, bins) pooled scalar per depth bin.
    """
    hidden_t = torch.as_tensor(hidden)
    gates_t = torch.as_tensor(gates)
    pos_t = torch.as_tensor(positions)

    bin_idx = _depth_bins(pos_t, bins, cube_size)
    reps_by_bin = []
    pooled = []
    eps = 1e-6
    for b in range(bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            reps_by_bin.append(hidden_t[:, :0])
            pooled.append(torch.zeros(hidden_t.size(0), 1, device=hidden_t.device))
            continue
        hidden_bin = hidden_t[:, mask] * gates_t[mask]
        reps_by_bin.append(hidden_bin)
        denom = gates_t[mask].sum() + eps
        pooled.append(hidden_bin.sum(dim=1, keepdim=True) / denom)
    pooled = torch.cat(pooled, dim=1)
    return reps_by_bin, pooled
