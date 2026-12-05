"""Run one training job on several GPUs with DDP or ZeRO-1, ZeRO-2 or ZeRO-3.

* DDP: each GPU keeps a full copy of the model and averages the gradients.
* ZeRO-1: DDP plus ``ZeroRedundancyOptimizer``, which divides the optimizer states.
* ZeRO-2: FSDP2 that divides the optimizer states and the gradients, and keeps
  the full weights from the forward pass to the end of the backward pass.
* ZeRO-3: FSDP2 that also divides the weights and gathers each layer when it is needed.

Each rank takes its own rows of one global batch, so two GPUs with one row each
do the same training as one GPU with gradient accumulation of 2.
"""

import os
from contextlib import nullcontext
from datetime import timedelta

import torch
import torch.distributed as dist

MODES = ("none", "ddp", "zero1", "zero2", "zero3")
SHARDED = ("zero2", "zero3")


def setup(cfg):
    """Start the process group and pick the device of this rank.

    Args:
        cfg: The run config. ``cfg["parallel"]`` selects the mode.

    Returns:
        A tuple ``(rank, world_size, device)``. Without a parallel mode, it is
        ``(0, 1, None)``.

    Raises:
        RuntimeError: If a parallel mode is set, but the process was not started by ``torchrun``.
    """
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
    """Destroy the process group, if it exists."""
    if dist.is_initialized():
        dist.destroy_process_group()


def broadcast(value):
    """Send a Python object from rank 0 to all ranks, and return it on each rank."""
    if not dist.is_initialized():
        return value
    box = [value]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def gather(value):
    """Collect one Python object from each rank, and return the list on each rank."""
    if not dist.is_initialized():
        return [value]
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, value)
    return out


def reduce(value, op):
    """All-reduce one number over the ranks with the given operation, and return the result."""
    if not dist.is_initialized():
        return value
    t = torch.tensor([float(value)], dtype=torch.float64)
    if dist.get_backend() == "nccl":
        t = t.cuda()
    dist.all_reduce(t, op=op)
    return t.item()


def mean(value):
    """Return the mean of a number over all ranks."""
    return reduce(value, dist.ReduceOp.SUM) / (dist.get_world_size() if dist.is_initialized() else 1)


def maximum(value):
    """Return the maximum of a number over all ranks."""
    return reduce(value, dist.ReduceOp.MAX)


def my_rows(batch, rank, world):
    """Return the rows of a global batch that belong to one rank.

    Args:
        batch: The global batch, with ``micro_batch * world`` rows.
        rank: The rank of this process.
        world: The number of ranks.
    """
    rows = batch.shape[0] // world
    return batch[rank * rows:(rank + 1) * rows]


def wrap(model, cfg, device):
    """Wrap the model for the parallel mode.

    DDP and ZeRO-1 use ``DistributedDataParallel`` with gradient bucket views.
    ZeRO-2 and ZeRO-3 apply FSDP2 ``fully_shard`` to each decoder layer and then to
    the whole model. ZeRO-3 frees the gathered weights after the forward pass of
    each layer, and ZeRO-2 keeps them.

    Args:
        model: The model, already on its device.
        cfg: The run config.
        device: The device of this rank.

    Returns:
        The wrapped model, or the same model without a parallel mode.
    """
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
    """Make the fused AdamW optimizer, or its ZeRO-1 version.

    Args:
        cfg: The run config.
        params: The parameters to train.
        kwargs: The AdamW arguments (learning rate, betas, eps, weight decay).
    """
    if cfg["parallel"] == "zero1":
        from torch.distributed.optim import ZeroRedundancyOptimizer

        return ZeroRedundancyOptimizer(params, optimizer_class=torch.optim.AdamW, fused=True, **kwargs)
    return torch.optim.AdamW(params, fused=True, **kwargs)


def gradient_sync(model, cfg, last):
    """Return a context that stops the gradient sync for a micro-batch that is not the last.

    With gradient accumulation, the ranks must average the gradients only once,
    after the last micro-batch. DDP uses ``no_sync``. FSDP2 uses
    ``set_requires_gradient_sync(False)``.

    Args:
        model: The wrapped model.
        cfg: The run config.
        last: ``True`` for the last micro-batch of the step.
    """
    if last or cfg["parallel"] == "none":
        return nullcontext()
    if cfg["parallel"] in SHARDED:
        model.set_requires_gradient_sync(False)
        return nullcontext()
    return model.no_sync()


def enable_sync(model, cfg):
    """Turn the FSDP2 gradient sync on again after a step."""
    if cfg["parallel"] in SHARDED:
        model.set_requires_gradient_sync(True)


def local(value):
    """Return the full value of a DTensor, or the value itself if it is a normal tensor."""
    return value.full_tensor() if hasattr(value, "full_tensor") else value


def predict(shape, cfg, world, tokens_per_rank, cuda):
    """Predict the memory of one step on each GPU.

    The rules start from the single-GPU prediction and change it:

    * ZeRO-1, 2 and 3 divide the optimizer states by the number of GPUs.
    * ZeRO-2 and 3 also divide the gradients.
    * DDP and ZeRO-1 keep the gradient buckets (4 bytes per parameter) at all times.
    * ZeRO-2 keeps the full weights during the step, plus its share.
    * ZeRO-3 keeps its share of the weights, plus one gathered embedding and one
      gathered layer.

    Args:
        shape: The ``ModelShape`` of the model.
        cfg: The run config.
        world: The number of GPUs.
        tokens_per_rank: Tokens in the micro-batch of one GPU.
        cuda: ``True`` on a GPU.

    Returns:
        A ``Prediction`` for one GPU.
    """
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
