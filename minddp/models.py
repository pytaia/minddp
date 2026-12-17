import torch
import torch.nn.functional as F

MODELS = ("linear", "mlp", "logistic", "softmax")


def outputs(cfg):
    return cfg.classes if cfg.model == "softmax" else 1


def make_model(cfg, features, device="cpu"):
    torch.manual_seed(cfg.seed + 1)
    if cfg.model == "mlp":
        model = torch.nn.Sequential(
            torch.nn.Linear(features, cfg.hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(cfg.hidden, 1),
        )
    else:
        model = torch.nn.Linear(features, outputs(cfg))
    return model.to(device=device, dtype=cfg.dtype)


def target(cfg, z):
    if cfg.model == "mlp":
        return torch.sin(z / cfg.features ** 0.5)
    if cfg.model == "logistic":
        return (z > 0).to(z.dtype)
    if cfg.model == "softmax":
        return z.argmax(1)
    return z


def loss_sum(cfg, model, x, y):
    out = model(x)
    if cfg.model == "logistic":
        return F.binary_cross_entropy_with_logits(out, y, reduction="sum")
    if cfg.model == "softmax":
        return F.cross_entropy(out, y, reduction="sum")
    return ((out - y) ** 2).sum()


@torch.no_grad()
def accuracy(cfg, state, x, y):
    if cfg.model not in ("logistic", "softmax"):
        return None
    model = make_model(cfg, x.shape[1])
    model.load_state_dict(state)
    out = model(x)
    pred = (out > 0).to(y.dtype) if cfg.model == "logistic" else out.argmax(1)
    return (pred == y).double().mean().item()
