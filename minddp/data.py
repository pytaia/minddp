import csv

import torch


def make_dataset(cfg):
    if cfg.data:
        return (*load_dataset(cfg.data, cfg.dtype), None, None)
    g = torch.Generator().manual_seed(cfg.seed)
    w = torch.randn(1, cfg.features, generator=g, dtype=cfg.dtype)
    b = torch.randn(1, dtype=cfg.dtype, generator=g)
    x = torch.randn(cfg.samples, cfg.features, generator=g, dtype=cfg.dtype)
    y = x @ w.T + b + cfg.noise * torch.randn(cfg.samples, 1, generator=g, dtype=cfg.dtype)
    return x, y, w, b


def load_dataset(path, dtype=torch.float64):
    with open(path, newline="") as f:
        t = torch.tensor([[float(v) for v in row] for row in csv.reader(f) if row], dtype=dtype)
    return t[:, :-1], t[:, -1:]


def save_dataset(path, x, y):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(torch.cat([x, y], 1).tolist())


def epoch_batches(cfg, n, epoch):
    g = torch.Generator().manual_seed(cfg.seed * 100003 + epoch)
    return torch.randperm(n, generator=g).split(cfg.batch_size)


def shard(indices, rank, world):
    return indices.tensor_split(world)[rank]
