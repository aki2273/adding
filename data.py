import torch
from torch.utils.data import DataLoader, TensorDataset


def build_modadd_datasets(p: int, train_frac: float, seed: int):
    xs = torch.arange(p, dtype=torch.long)
    ys = torch.arange(p, dtype=torch.long)
    grid = torch.cartesian_prod(xs, ys)
    labels = (grid[:, 0] + grid[:, 1]) % p

    total = grid.size(0)
    gen = torch.Generator()
    gen.manual_seed(seed)
    perm = torch.randperm(total, generator=gen)

    train_size = max(1, int(total * train_frac))
    train_idx = perm[:train_size]
    test_idx = perm[train_size:]

    train = TensorDataset(grid[train_idx, 0], grid[train_idx, 1], labels[train_idx])
    test = TensorDataset(grid[test_idx, 0], grid[test_idx, 1], labels[test_idx])
    return train, test


def build_digitadd_dataset():
    xs = torch.arange(10, dtype=torch.long)
    ys = torch.arange(10, dtype=torch.long)
    grid = torch.cartesian_prod(xs, ys)
    labels = grid[:, 0] + grid[:, 1]
    return TensorDataset(grid[:, 0], grid[:, 1], labels)


def build_dataloader(dataset: TensorDataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
