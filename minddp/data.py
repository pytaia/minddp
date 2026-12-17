import csv

import torch

from .models import outputs, target


def make_dataset(cfg):
    if cfg.data:
        return (*load_dataset(cfg.data, cfg.dtype, cfg.model == "softmax"), None, None)
    g = torch.Generator().manual_seed(cfg.seed)
    k = outputs(cfg)
    w = torch.randn(k, cfg.features, generator=g, dtype=cfg.dtype)
    b = torch.randn(k, dtype=cfg.dtype, generator=g)
    x = torch.randn(cfg.samples, cfg.features, generator=g, dtype=cfg.dtype)
    z = x @ w.T + b + cfg.noise * torch.randn(cfg.samples, k, generator=g, dtype=cfg.dtype)
    return x, target(cfg, z), w, b


def load_dataset(path, dtype=torch.float64, labels=False):
    with open(path, newline="") as f:
        t = torch.tensor([[float(v) for v in row] for row in csv.reader(f) if row], dtype=dtype)
    return t[:, :-1], t[:, -1].long() if labels else t[:, -1:]


def save_dataset(path, x, y):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(torch.cat([x, y.reshape(len(y), -1).to(x.dtype)], 1).tolist())


def epoch_batches(cfg, n, epoch):
    g = torch.Generator().manual_seed(cfg.seed * 100003 + epoch)
    return torch.randperm(n, generator=g).split(cfg.batch_size)


def shard(indices, rank, world):
    return indices.tensor_split(world)[rank]
