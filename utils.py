import json
import os
import random
import time

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(require_cuda: bool = True) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if require_cuda:
        print("WARNING: CUDA not available, using CPU.")
    return torch.device("cpu")


def ensure_dir(path: str) -> str:
    # Handle cases where a previous run created a symlink or file at this path.
    # In particular, WSL + Windows drives can leave behind broken symlinks.
    if os.path.lexists(path) and not os.path.isdir(path):
        try:
            os.unlink(path)
        except IsADirectoryError:
            pass
    os.makedirs(path, exist_ok=True)
    return path


def save_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "get"):
        return x.get()
    return np.asarray(x)
