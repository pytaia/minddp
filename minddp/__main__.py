import argparse
import time

import torch

from .config import Config
from .data import make_dataset
from .models import MODELS, accuracy
from .train import compare, train_distributed, train_single


def main():
    p = argparse.ArgumentParser(prog="minddp")
    p.add_argument("--model", choices=MODELS, default=Config.model)
    p.add_argument("--world", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--samples", type=int, default=Config.samples)
    p.add_argument("--features", type=int, default=Config.features)
    p.add_argument("--noise", type=float, default=Config.noise)
    p.add_argument("--hidden", type=int, default=Config.hidden)
    p.add_argument("--classes", type=int, default=Config.classes)
    p.add_argument("--batch-size", type=int, default=Config.batch_size)
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--lr", type=float, default=Config.lr)
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--data")
    p.add_argument("--sync", choices=["allreduce", "ring", "none"], default=Config.sync)
    p.add_argument("--device", choices=["cpu", "cuda"], default=Config.device)
    p.add_argument("--float32", action="store_true")
    a = p.parse_args()
    cfg = Config(
        model=a.model,
        samples=a.samples,
        features=a.features,
        noise=a.noise,
        hidden=a.hidden,
        classes=a.classes,
        batch_size=a.batch_size,
        epochs=a.epochs,
        lr=a.lr,
        seed=a.seed,
        data=a.data,
        sync=a.sync,
        device=a.device,
        dtype=torch.float32 if a.float32 else torch.float64,
    )
    x, y, w, b = make_dataset(cfg)
    t = time.perf_counter()
    ref = train_single(cfg)
    acc = accuracy(cfg, ref["state"], x, y)
    err = ""
    if cfg.model == "linear" and w is not None:
        err = (f"  |w-w*|={(ref['state']['weight'] - w).abs().max():.4f}"
               f"  |b-b*|={(ref['state']['bias'] - b).abs().max():.4f}")
    if acc is not None:
        err = f"  accuracy={acc:.4f}"
    print(f"single  loss={ref['losses'][-1]:.6f}{err}  {time.perf_counter() - t:.2f}s")
    for world in a.world:
        t = time.perf_counter()
        res = train_distributed(cfg, world)
        print(f"world={world}  loss={res['losses'][-1]:.6f}  vs_single={compare(ref, res):.2e}  "
              f"between_ranks={max(res['divergence']):.2e}  {time.perf_counter() - t:.2f}s")


if __name__ == "__main__":
    main()
