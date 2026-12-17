from dataclasses import dataclass

import torch

from .models import MODELS


@dataclass(frozen=True)
class Config:
    model: str = "linear"
    samples: int = 1024
    features: int = 8
    noise: float = 0.1
    hidden: int = 16
    classes: int = 3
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
        if self.model not in MODELS:
            raise ValueError(f"unknown model: {self.model}")
