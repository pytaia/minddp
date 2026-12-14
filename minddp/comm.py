import torch
import torch.distributed as dist


def ring_all_reduce(t):
    world, rank = dist.get_world_size(), dist.get_rank()
    if world == 1:
        return t
    chunks = list(t.tensor_split(world))
    right, left = (rank + 1) % world, (rank - 1) % world
    for phase in range(2 * (world - 1)):
        send_i = (rank - phase) % world
        recv_i = (rank - phase - 1) % world
        buf = torch.empty_like(chunks[recv_i])
        reqs = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, chunks[send_i].contiguous(), right),
            dist.P2POp(dist.irecv, buf, left),
        ])
        for r in reqs:
            r.wait()
        if phase < world - 1:
            chunks[recv_i] += buf
        else:
            chunks[recv_i].copy_(buf)
    return t


def sync_gradients(params, mode="allreduce"):
    if mode == "none":
        return
    grads = [p.grad for p in params]
    flat = torch.cat([g.reshape(-1) for g in grads])
    if mode == "ring":
        ring_all_reduce(flat)
    else:
        dist.all_reduce(flat)
    for g, s in zip(grads, flat.split([g.numel() for g in grads])):
        g.copy_(s.view_as(g))


def broadcast_parameters(params, src=0):
    with torch.no_grad():
        for p in params:
            dist.broadcast(p, src)


def max_divergence(params):
    flat = torch.cat([p.detach().reshape(-1) for p in params])
    ref = flat.clone()
    dist.broadcast(ref, 0)
    diff = (flat - ref).abs().max()
    dist.all_reduce(diff, op=dist.ReduceOp.MAX)
    return diff.item()
