"""A small LoRA adapter for the linear layers of a transformer.

LoRA freezes the base weights and trains a low-rank update ``B @ A`` beside
each target layer. We use it as a reference row: it saves the gradient and
optimizer memory of the frozen weights, but it is not a full fine-tune.
"""

import math

import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """A frozen linear layer with a trainable low-rank update.

    The output is ``base(x) + (x @ A.T @ B.T) * alpha / rank``. ``A`` starts
    with Kaiming-uniform values and ``B`` starts at zero, so the first output is
    equal to the output of the base layer.

    Args:
        base: The ``nn.Linear`` layer to adapt. Its weight is frozen.
        rank: The rank ``r`` of the update.
        alpha: The scale numerator. The update is multiplied by ``alpha / rank``.
    """
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=base.weight.dtype, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        """Return the base output plus the scaled low-rank update."""
        return self.base(x) + (x @ self.lora_a.T @ self.lora_b.T) * self.scale


def apply_lora(model, rank, alpha):
    """Freeze a model and put a LoRA adapter on each target projection.

    The targets are the seven projections in ``TARGETS``: q, k, v and o of the
    attention, and gate, up and down of the MLP. All other weights stay frozen.

    Args:
        model: The model to change in place.
        rank: The rank of each adapter.
        alpha: The scale numerator of each adapter.

    Returns:
        The same model, with the adapters in place.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in TARGETS and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, rank, alpha))
    return model


def lora_params(shape, rank):
    """Return the number of trainable LoRA parameters for a model shape.

    Each adapted layer adds ``rank * (in_features + out_features)`` parameters.

    Args:
        shape: The ``ModelShape`` of the model.
        rank: The rank of each adapter.

    Returns:
        The total number of trainable parameters over all layers.
    """
    q, kv = shape.n_heads * shape.head_dim, shape.n_kv_heads * shape.head_dim
    h, i = shape.hidden, shape.intermediate
    in_out = (h + q) + 2 * (h + kv) + (q + h) + 2 * (h + i) + (i + h)
    return shape.n_layers * rank * in_out
