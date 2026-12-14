from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Config:
    samples: int = 1024
    features: int = 8
    noise: float = 0.1
    batch_size: int = 64
    epochs: int = 20
    lr: float = 0.05
    seed: int = 0
    data: str | None = None
    sync: str = "allreduce"
    device: str = "cpu"
    dtype: torch.dtype = torch.float64
    timeout: float = 60

    def __post_init__(self):
        if self.sync not in ("allreduce", "ring", "none"):
            raise ValueError(f"unknown sync mode: {self.sync}")
