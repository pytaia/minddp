import pickle
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .comm import broadcast_parameters, max_divergence, sync_gradients
from .data import epoch_batches, make_dataset, shard


def make_model(cfg, features, device):
    torch.manual_seed(cfg.seed + 1)
    return torch.nn.Linear(features, 1).to(device=device, dtype=cfg.dtype)


def sse(model, x, y):
    return ((model(x) - y) ** 2).sum()


def sgd_step(params, lr):
    with torch.no_grad():
        for p in params:
            p -= lr * p.grad
            p.grad = None


def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_single(cfg):
    x, y = (t.to(cfg.device) for t in make_dataset(cfg)[:2])
    model = make_model(cfg, x.shape[1], cfg.device)
    params = list(model.parameters())
    losses = []
    for epoch in range(cfg.epochs):
        for idx in epoch_batches(cfg, len(x), epoch):
            idx = idx.to(cfg.device)
            (sse(model, x[idx], y[idx]) / len(idx)).backward()
            sgd_step(params, cfg.lr)
        with torch.no_grad():
            losses.append((sse(model, x, y) / len(x)).item())
    return {"state": snapshot(model), "losses": losses}


def _worker(rank, world, cfg, init, queue):
    cuda = cfg.device == "cuda"
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if cuda else "gloo", init_method=init, rank=rank, world_size=world,
                            timeout=timedelta(seconds=cfg.timeout), device_id=device if cuda else None)
    try:
        x, y = (t.to(device) for t in make_dataset(cfg)[:2])
        model = make_model(cfg, x.shape[1], device)
        params = list(model.parameters())
        broadcast_parameters(params)
        own = shard(torch.arange(len(x)), rank, world).to(device)
        losses, divergence = [], []
        for epoch in range(cfg.epochs):
            for idx in epoch_batches(cfg, len(x), epoch):
                local = shard(idx, rank, world).to(device)
                (sse(model, x[local], y[local]) / len(idx)).backward()
                sync_gradients(params, cfg.sync)
                sgd_step(params, cfg.lr)
            with torch.no_grad():
                total = sse(model, x[own], y[own])
                dist.all_reduce(total)
            losses.append(total.item() / len(x))
            divergence.append(max_divergence(params))
        if rank == 0:
            queue.put(pickle.dumps({"state": snapshot(model), "losses": losses, "divergence": divergence}))
    finally:
        dist.destroy_process_group()


def train_distributed(cfg, world):
    queue = mp.get_context("spawn").SimpleQueue()
    with tempfile.TemporaryDirectory() as d:
        init = (Path(d) / "init").as_uri()
        ctx = mp.spawn(_worker, args=(world, cfg, init, queue), nprocs=world, join=False)
        result = None
        while not ctx.join(0.1):
            if not queue.empty():
                result = queue.get()
    return pickle.loads(result or queue.get())


def compare(a, b):
    return max((a["state"][k] - b["state"][k]).abs().max().item() for k in a["state"])
