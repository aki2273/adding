import torch


def build_forward_knn_graph(
    positions: torch.Tensor,
    k: int,
    forward_only: bool = True,
    radius: float = 0.0,
):
    """
    Build incoming kNN sources for each target node.
    Returns neighbor_idx (N, k) and neighbor_mask (N, k).
    """
    n = positions.size(0)
    dist = torch.cdist(positions, positions)
    dist.fill_diagonal_(float("inf"))

    if forward_only:
        depth = positions[:, 0]
        depth_src = depth[:, None]
        depth_dst = depth[None, :]
        forward_mask = depth_src < depth_dst
        dist = dist.masked_fill(~forward_mask, float("inf"))

    if radius and radius > 0.0:
        dist = dist.masked_fill(dist > radius, float("inf"))

    k = max(1, min(k, n))
    vals, idx = torch.topk(dist, k, dim=0, largest=False)
    neighbor_idx = idx.transpose(0, 1).contiguous()
    neighbor_dist = vals.transpose(0, 1).contiguous()
    neighbor_mask = torch.isfinite(neighbor_dist)
    return neighbor_idx, neighbor_mask
