import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from minddp import (
    Config,
    compare,
    epoch_batches,
    make_dataset,
    ring_all_reduce,
    save_dataset,
    shard,
    train_distributed,
    train_single,
)
from minddp.train import make_model, sse

CFG = Config(samples=200, features=5, batch_size=32, epochs=5, lr=0.1)


def test_dataset_is_deterministic():
    a, b = make_dataset(CFG), make_dataset(CFG)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("world", [1, 2, 3, 7])
def test_shards_cover_batch_exactly_once(world):
    for idx in epoch_batches(CFG, CFG.samples, 0):
        parts = [shard(idx, r, world) for r in range(world)]
        assert torch.equal(torch.cat(parts), idx)


def _ring_worker(rank, world, init, numel):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    try:
        t = torch.arange(numel, dtype=torch.float64) * (rank + 1)
        expected = t.clone()
        dist.all_reduce(expected)
        assert torch.allclose(ring_all_reduce(t), expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world,numel", [(2, 9), (3, 10), (4, 3)])
def test_ring_matches_all_reduce(world, numel, tmp_path):
    mp.spawn(_ring_worker, args=(world, (tmp_path / "init").as_uri(), numel), nprocs=world)


@pytest.mark.parametrize("sync", ["allreduce", "ring"])
@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_distributed_matches_single(world, sync):
    cfg = Config(**{**CFG.__dict__, "sync": sync})
    ref, res = train_single(cfg), train_distributed(cfg, world)
    assert max(res["divergence"]) == 0
    assert compare(ref, res) < 1e-12
    assert res["losses"] == pytest.approx(ref["losses"], rel=1e-10)


def test_uneven_shards_float32():
    cfg = Config(samples=101, features=3, batch_size=10, epochs=3, dtype=torch.float32)
    assert compare(train_single(cfg), train_distributed(cfg, 3)) < 1e-5


def test_converges_to_true_parameters():
    cfg = Config(noise=0.01, epochs=30)
    _, _, w, b = make_dataset(cfg)
    state = train_distributed(cfg, 2)["state"]
    assert (state["weight"] - w).abs().max() < 0.01
    assert (state["bias"] - b).abs().max() < 0.01


def test_manual_sgd_matches_torch_optim():
    x, y, _, _ = make_dataset(CFG)
    model = make_model(CFG, x.shape[1], "cpu")
    opt = torch.optim.SGD(model.parameters(), lr=CFG.lr)
    for epoch in range(CFG.epochs):
        for idx in epoch_batches(CFG, len(x), epoch):
            opt.zero_grad()
            (sse(model, x[idx], y[idx]) / len(idx)).backward()
            opt.step()
    state = train_single(CFG)["state"]
    assert all(torch.allclose(state[k], v) for k, v in model.state_dict().items())


@pytest.mark.parametrize("sync", ["allreduce", "ring"])
def test_batch_smaller_than_world(sync):
    cfg = Config(samples=30, features=2, batch_size=3, epochs=2, sync=sync)
    res = train_distributed(cfg, 5)
    assert max(res["divergence"]) == 0
    assert compare(train_single(cfg), res) < 1e-12


@pytest.mark.parametrize("sync", ["allreduce", "ring"])
def test_eight_processes(sync):
    cfg = Config(**{**CFG.__dict__, "sync": sync})
    res = train_distributed(cfg, 8)
    assert max(res["divergence"]) == 0
    assert compare(train_single(cfg), res) < 1e-12


@pytest.mark.parametrize("sync", ["allreduce", "ring"])
@pytest.mark.parametrize("seed,lr,batch_size", [(1, 0.01, 1), (7, 0.2, 200), (42, 0.05, 17)])
def test_various_settings(seed, lr, batch_size, sync):
    cfg = Config(**{**CFG.__dict__, "sync": sync, "seed": seed, "lr": lr, "batch_size": batch_size, "epochs": 2})
    assert compare(train_single(cfg), train_distributed(cfg, 3)) < 1e-12


def test_without_sync_ranks_diverge():
    cfg = Config(**{**CFG.__dict__, "sync": "none"})
    res = train_distributed(cfg, 2)
    assert max(res["divergence"]) > 1e-3
    assert compare(train_single(cfg), res) > 1e-3


def test_loaded_dataset(tmp_path):
    x, y, _, _ = make_dataset(CFG)
    path = tmp_path / "data.csv"
    save_dataset(path, x, y)
    cfg = Config(**{**CFG.__dict__, "data": str(path), "samples": 0, "features": 0})
    ref = train_single(cfg)
    assert compare(ref, train_single(CFG)) < 1e-12
    assert compare(ref, train_distributed(cfg, 3)) < 1e-12


def test_unknown_sync_mode():
    with pytest.raises(ValueError):
        Config(sync="bogus")


def test_worker_error_is_raised(tmp_path):
    cfg = Config(**{**CFG.__dict__, "data": str(tmp_path / "missing.csv")})
    with pytest.raises(mp.ProcessRaisedException, match="FileNotFoundError"):
        train_distributed(cfg, 2)
