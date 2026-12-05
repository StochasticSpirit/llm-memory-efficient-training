"""Predict the peak GPU memory of a training step before the run.

The model counts the bytes of each part of a step (weights, gradients, optimizer
states, saved activations, logits, temporary buffers and allocator rounding).
It then compares five phases of the step and gives the largest one as the peak:

* phase A: the end of the forward pass, with all saved activations and logits;
* phase B: the optimizer step;
* phase C: the end of the backward pass, with the temporary embedding gradients;
* phase D: the recompute of one layer with gradient checkpointing;
* phase F: the forward pass, with the autocast weight cache and the logits.

The two-GPU version for DDP and ZeRO is in ``membudget.parallel.predict``.
"""

from dataclasses import asdict, dataclass

import torch

from membudget.lora import lora_params

GIB = 2**30
MIB = 2**20
CUBLAS_WORKSPACE = 64 * MIB
LOGITS_COPIES = 3

# Bytes per parameter (weight, grad, cast cache) and bytes per saved activation value (act)
PRECISION = {
    "fp32": {"weight": 4, "grad": 4, "act": 4, "cast_cache": 0},
    "bf16-autocast": {"weight": 4, "grad": 4, "act": 2, "cast_cache": 2},
}
# state represents the bytes per parameter that stay between steps (m & v) 
# temp represents bytes per parameter that exist only inside optimizer.step()
OPTIMIZER = {
    "adamw": {"state": 8, "temp": 0},
    "adamw-foreach": {"state": 8, "temp": 4}, # foreach will be more memory intensive
    "adamw8bit": {"state": 2, "temp": 0},
    "sgd": {"state": 0, "temp": 0},
}


def block_waste(size):
    """Return the bytes that the CUDA caching allocator adds to one large block.

    A block of 10 MiB or more is rounded up to a multiple of 2 MiB. If the
    remainder is more than 1 MiB, the allocator splits it off, so it is not lost.

    Args:
        size: The requested size in bytes.

    Returns:
        The lost bytes: 0 to 1 MiB.
    """
    if size < 10 * MIB:
        return 0
    waste = -size % (2 * MIB)
    return waste if waste <= MIB else 0


# make ModelShape from the list of typed fields
@dataclass
class ModelShape:
    """The architecture numbers that the memory model needs.

    Attributes:
        n_params: Total number of parameters.
        n_layers: Number of decoder layers.
        hidden: Hidden size.
        intermediate: Intermediate size of the MLP.
        n_heads: Number of query heads.
        n_kv_heads: Number of key and value heads.
        head_dim: Size of one head.
        vocab: Vocabulary size.
        tied_embeddings: ``True`` if the input embedding and the LM head share one weight.
    """
    n_params: int
    n_layers: int
    hidden: int
    intermediate: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    tied_embeddings: bool

    @property
    def embed_params(self):
        """Number of parameters in the embedding matrix: ``vocab * hidden``."""
        return self.vocab * self.hidden

    @property
    def activation_bytes_per_token_layer(self):
        """Bytes that one decoder layer saves for the backward pass, per token, in fp32.

        The formula is ``4 * (6h + 4q + 4kv + 4i + 2a + g + 2)``, with ``h`` the hidden
        size, ``q`` and ``kv`` the query and key/value widths, ``i`` the MLP size, ``a``
        the query heads and ``g`` the key/value heads.
        """
        q, kv = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        values = 6 * self.hidden + 4 * q + 4 * kv + 4 * self.intermediate + 2 * self.n_heads + self.n_kv_heads + 2
        return 4 * values

    @property
    def activation_bytes_per_token_layer_bf16(self):
        """Bytes that one decoder layer saves for the backward pass, per token, under bf16 autocast.

        The matmul inputs are bf16 (2 bytes), but the norms and some other values stay
        fp32. The formula is ``26h + 10q + 10kv + 8i + 4(2a + g + 2)``.
        """
        q, kv = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        norms = 4 * (2 * self.n_heads + self.n_kv_heads + 2)
        return 26 * self.hidden + 10 * q + 10 * kv + 8 * self.intermediate + norms

    @property
    def layer_matrix_params(self):
        """Number of parameters in the seven weight matrices of one decoder layer."""
        q, kv = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        return 2 * self.hidden * q + 2 * self.hidden * kv + 3 * self.hidden * self.intermediate

    @property
    def small_params(self):
        """Number of parameters outside the weight matrices (for example, the norms)."""
        return self.n_params - self.matrix_params

    @property
    def matrix_params(self):
        """Number of parameters in all weight matrices, with the embedding (and the LM head if it is not tied)."""
        return self.n_layers * self.layer_matrix_params + self.embed_params * (1 if self.tied_embeddings else 2)

    @property
    def n_tensors(self):
        """Number of parameter tensors: 11 for each layer, plus the embedding, the final norm and an untied LM head."""
        return 11 * self.n_layers + (2 if self.tied_embeddings else 3)

    def rounding_for(self, bytes_per_value):
        """Return the allocator rounding of one full set of weight matrices.

        Args:
            bytes_per_value: Size of one value: 4 for fp32, 2 for bf16, 1 for 8-bit.

        Returns:
            The lost bytes over all matrices, from ``block_waste``.
        """
        q, kv, b = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim, bytes_per_value
        layer = 2 * block_waste(b * self.hidden * q) + 2 * block_waste(b * self.hidden * kv)
        layer += 3 * block_waste(b * self.hidden * self.intermediate)
        return self.n_layers * layer + block_waste(b * self.embed_params)

    @property
    def rounding_bytes(self):
        """Allocator rounding of the fp32 weights (or of one fp32 copy, such as the gradients)."""
        return self.rounding_for(4)


def shape_from_config(config):
    """Make a ``ModelShape`` from a Hugging Face model config.

    The model is built on the meta device, so no memory is used. The parameter
    count is the real count of the built model.

    Args:
        config: A ``transformers`` config, for example from ``AutoConfig``.

    Returns:
        The ``ModelShape`` of the model.
    """
    from transformers import AutoModelForCausalLM

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    n_heads = config.num_attention_heads
    return ModelShape(
        n_params=sum(p.numel() for p in model.parameters()),
        n_layers=config.num_hidden_layers,
        hidden=config.hidden_size,
        intermediate=config.intermediate_size,
        n_heads=n_heads,
        n_kv_heads=getattr(config, "num_key_value_heads", n_heads),
        head_dim=getattr(config, "head_dim", None) or config.hidden_size // n_heads,
        vocab=config.vocab_size,
        tied_embeddings=bool(getattr(config, "tie_word_embeddings", False)),
    )


@dataclass
class Prediction:
    """The predicted bytes of each part of a step, and the peak of each phase.

    All fields are bytes. The properties add the fields that are alive at the same
    time in each phase. ``peak`` is the largest phase.
    """
    weights: int
    grads: int
    optimizer: int
    optimizer_temp: int
    cast_cache: int
    embed_grad_temp: int
    activations: float = 0.0 # keep zero so prediction can be made without it
    logits: float = 0.0      # keep zero so prediction can be made without it
    workspace: int = 0
    rounding: int = 0
    recompute: float = 0.0
    forward_extra: float = 0.0
    accumulated: int = 0
    state_rounding: int = 0

    @property
    def after_load(self):
        """Memory after the model is on the GPU: weights plus rounding."""
        return self.weights + self.rounding

    @property
    def between_steps(self):
        """Memory between two steps: weights, optimizer states, cuBLAS workspace and rounding."""
        return self.weights + self.optimizer + self.workspace + self.rounding + self.state_rounding

    @property
    def phase_a(self):
        """Phase A, the end of the forward pass: saved activations, logits and the autocast cache."""
        return self.between_steps + self.accumulated + self.cast_cache + self.activations + self.logits

    @property
    def phase_f(self):
        """Phase F, inside the forward pass: activations, the autocast cache and the logits copies."""
        return self.between_steps + self.accumulated + self.activations + self.forward_extra
    @property
    def phase_b(self):
        """Phase B, the optimizer step: gradients and the optimizer temporaries."""
        return self.between_steps + self.grads + self.rounding + self.optimizer_temp

    @property
    def phase_c(self):
        """Phase C, the end of the backward pass: gradients and the temporary embedding gradients."""
        return self.between_steps + self.grads + self.rounding + self.embed_grad_temp

    @property
    def phase_d(self):
        """Phase D, the recompute of one layer with gradient checkpointing. It is 0 without checkpointing."""
        return self.between_steps + self.grads + self.rounding + self.recompute if self.recompute else 0

    @property
    def peak(self):
        """The predicted peak: the largest of the five phases."""
        return max(self.phase_a, self.phase_b, self.phase_c, self.phase_d, self.phase_f)

    @property
    def peak_phase(self):
        """The name of the phase that gives the peak."""
        phases = {"activations": self.phase_a, "optimizer_step": self.phase_b, "backward_end": self.phase_c,
                  "recompute": self.phase_d, "forward": self.phase_f}
        return max(phases, key=phases.get)

    def as_dict(self):
        """Return all fields and phases as one dict of bytes."""
        d = asdict(self)
        for k in ("after_load", "between_steps", "phase_a", "phase_b", "phase_c", "phase_d", "phase_f", "peak"):
            d[k] = getattr(self, k)
        return d

    def as_gib(self):
        """Return all fields and phases in GiB, rounded to 3 decimals."""
        return {k: round(v / GIB, 3) for k, v in self.as_dict().items()}


def lora_activation_bytes(shape, rank, bf16):
    """Return the bytes that one layer saves per token when LoRA is on.

    The frozen layers do not save the inputs of their weight gradients. The
    adapters save a small extra value of size ``rank``.

    Args:
        shape: The ``ModelShape`` of the model.
        rank: The LoRA rank.
        bf16: ``True`` under bf16 autocast.

    Returns:
        Bytes per token for one layer.
    """
    q, kv = shape.n_heads * shape.head_dim, shape.n_kv_heads * shape.head_dim
    if bf16:
        return shape.activation_bytes_per_token_layer_bf16 - (8 * shape.hidden + 2 * q + 2 * kv) + 14 * rank
    return shape.activation_bytes_per_token_layer - 4 * (2 * shape.hidden + q + kv) + 28 * rank


def is_validated(precision, optimizer, grad_ckpt, grad_accum=1, lora_rank=0):
    """Return ``True`` if the formula for this configuration was fitted on the baseline sweep.

    Only fp32 AdamW, and bf16 autocast without checkpointing, are in that set.
    All other configurations are blind predictions.
    """
    if optimizer != "adamw" or grad_accum != 1 or lora_rank:
        return False
    return precision == "fp32" or not grad_ckpt


def state_bytes(shape, optimizer):
    """Return the bytes of the optimizer states.

    AdamW keeps two fp32 states (8 bytes per parameter). 8-bit AdamW keeps two
    8-bit states for each matrix (with one fp32 scale per block of 256 values),
    fp32 states for the small tensors, and a fixed buffer for each tensor.

    Args:
        shape: The ``ModelShape`` of the model.
        optimizer: A key of ``OPTIMIZER``.

    Returns:
        The state bytes.
    """
    if optimizer != "adamw8bit":
        return OPTIMIZER[optimizer]["state"] * shape.n_params
    scales = 2 * 4 * (shape.matrix_params // 256)
    return 2 * shape.matrix_params + scales + 8 * shape.small_params + 2 * 256 * 4 * shape.n_tensors


def predict(shape, precision="fp32", optimizer="adamw", tokens=0, cuda=False, grad_ckpt=False, grad_accum=1, lora_rank=0):
    """Predict the memory of one training step on one GPU.

    Args:
        shape: The ``ModelShape`` of the model.
        precision: ``"fp32"`` or ``"bf16-autocast"``.
        optimizer: ``"adamw"`` or ``"adamw8bit"``.
        tokens: Tokens in one micro-batch (``micro_batch * seq_len``). With 0,
            only the static memory is predicted.
        cuda: ``True`` to add the cuBLAS workspace and the allocator rounding.
        grad_ckpt: ``True`` with gradient checkpointing.
        grad_accum: Number of micro-batches in one optimizer step.
        lora_rank: LoRA rank, or 0 for a full fine-tune.

    Returns:
        A ``Prediction``. Its ``peak`` is the predicted peak allocated memory.

    Raises:
        NotImplementedError: If LoRA is used with an optimizer other than AdamW.
    """
    p = PRECISION[precision]
    n, bf16, e = shape.n_params, precision == "bf16-autocast", shape.embed_params
    tied = shape.tied_embeddings
    layer = shape.activation_bytes_per_token_layer_bf16 if bf16 else shape.activation_bytes_per_token_layer
    trainable = lora_params(shape, lora_rank) if lora_rank else n
    if lora_rank:
        layer = lora_activation_bytes(shape, lora_rank, bf16)
    saved = 4 * shape.hidden if grad_ckpt else layer
    all_cast = p["cast_cache"] * (e + shape.n_layers * shape.layer_matrix_params + (trainable if lora_rank else 0))
    outside = (10 if bf16 else 12) * shape.hidden + 12
    logits = tokens * shape.vocab * 4
    embed_copies = (1 if bf16 else 2) if tied and not lora_rank else 0
    recompute = 0
    if grad_ckpt and tokens:
        recompute = tokens * (layer + 4 * shape.hidden + 2 * shape.intermediate * p["act"])
        recompute += p["cast_cache"] * shape.layer_matrix_params + p["act"] * shape.hidden * shape.intermediate
        if grad_accum == 1:
            recompute -= p["grad"] * shape.layer_matrix_params + (0 if tied else p["grad"] * e)
        else:
            recompute += p["grad"] * e
    cuda_state = optimizer.startswith("adamw") and cuda and not lora_rank
    if lora_rank and optimizer != "adamw":
        raise NotImplementedError("LoRA is predicted with adamw only")
    return Prediction(
        weights=(n + (trainable if lora_rank else 0)) * p["weight"],
        grads=trainable * p["grad"],
        optimizer=8 * trainable if lora_rank else state_bytes(shape, optimizer),
        optimizer_temp=trainable * OPTIMIZER[optimizer]["temp"],
        cast_cache=e * p["cast_cache"] if grad_ckpt else all_cast,
        embed_grad_temp=(embed_copies + (grad_accum > 1)) * e * p["grad"],
        activations=tokens * (shape.n_layers * saved + outside),
        logits=LOGITS_COPIES * logits,
        workspace=CUBLAS_WORKSPACE if cuda else 0,
        rounding=shape.rounding_bytes if cuda else 0,
        recompute=recompute,
        forward_extra=(p["cast_cache"] * (e + trainable) if lora_rank else all_cast) + (2.5 if bf16 else 2) * logits,
        accumulated=trainable * p["grad"] + (shape.rounding_bytes if cuda else 0) if grad_accum > 1 else 0,
        state_rounding=2 * shape.rounding_for(1 if optimizer == "adamw8bit" else 4) if cuda_state else 0,
    )


def fits(prediction, gpu_bytes, context_bytes=0, margin_bytes=0):
    """Return ``True`` if the predicted peak fits on a GPU.

    Args:
        prediction: A ``Prediction``.
        gpu_bytes: Total memory of the GPU in bytes.
        context_bytes: Memory that the CUDA context uses outside PyTorch.
        margin_bytes: An extra safety margin.
    """
    return prediction.peak + context_bytes + margin_bytes <= gpu_bytes
