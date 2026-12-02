import os
from contextlib import nullcontext
from datetime import timedelta

import torch
import torch.distributed as dist

MODES = ("none", "ddp", "zero1", "zero2", "zero3")
SHARDED = ("zero2", "zero3")


def setup(cfg):
    if cfg["parallel"] == "none":
        return 0, 1, None
    if "WORLD_SIZE" not in os.environ:
        raise RuntimeError(f"parallel={cfg['parallel']} needs torchrun (WORLD_SIZE is not set)")
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ["RANK"]))
    cuda = cfg["device"] != "cpu" and torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=10))
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    return dist.get_rank(), world, device


def teardown():
    if dist.is_initialized():
        dist.destroy_process_group()


def broadcast(value):
    if not dist.is_initialized():
        return value
    box = [value]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def gather(value):
    if not dist.is_initialized():
        return [value]
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, value)
    return out


def reduce(value, op):
    if not dist.is_initialized():
        return value
    t = torch.tensor([float(value)], dtype=torch.float64)
    if dist.get_backend() == "nccl":
        t = t.cuda()
    dist.all_reduce(t, op=op)
    return t.item()


def mean(value):
    return reduce(value, dist.ReduceOp.SUM) / (dist.get_world_size() if dist.is_initialized() else 1)


def maximum(value):
    return reduce(value, dist.ReduceOp.MAX)


def my_rows(batch, rank, world):
    rows = batch.shape[0] // world
    return batch[rank * rows:(rank + 1) * rows]


def wrap(model, cfg, device):
    mode = cfg["parallel"]
    if mode in ("ddp", "zero1"):
        from torch.nn.parallel import DistributedDataParallel

        ids = [device.index] if device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=ids, gradient_as_bucket_view=True)
    if mode in SHARDED:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh(device.type, (dist.get_world_size(),))
        reshard = mode == "zero3"
        for layer in model.model.layers:
            fully_shard(layer, mesh=mesh, reshard_after_forward=reshard)
        fully_shard(model, mesh=mesh, reshard_after_forward=reshard)
    return model


def optimizer(cfg, params, kwargs):
    if cfg["parallel"] == "zero1":
        from torch.distributed.optim import ZeroRedundancyOptimizer

        return ZeroRedundancyOptimizer(params, optimizer_class=torch.optim.AdamW, fused=True, **kwargs)
    return torch.optim.AdamW(params, fused=True, **kwargs)


def gradient_sync(model, cfg, last):
    if last or cfg["parallel"] == "none":
        return nullcontext()
    if cfg["parallel"] in SHARDED:
        model.set_requires_gradient_sync(False)
        return nullcontext()
    return model.no_sync()


def enable_sync(model, cfg):
    if cfg["parallel"] in SHARDED:
        model.set_requires_gradient_sync(True)


def local(value):
    return value.full_tensor() if hasattr(value, "full_tensor") else value


def predict(shape, cfg, world, tokens_per_rank, cuda):
    from membudget import memory_model as mm

    p = mm.predict(shape, cfg["precision"], "adamw", tokens_per_rank, cuda, cfg["grad_ckpt"], cfg["grad_accum"])
    mode, n = cfg["parallel"], shape.n_params
    if mode in ("zero1", "zero2", "zero3"):
        p.optimizer //= world
    if mode in ("ddp", "zero1"):
        p.accumulated = max(p.accumulated, p.grads)
    if mode in SHARDED:
        p.grads //= world
    if mode == "zero3":
        p.weights = p.weights // world + 4 * (shape.embed_params + shape.layer_matrix_params)
    if mode == "zero2":
        p.weights = p.weights // world + 4 * n
    return p
