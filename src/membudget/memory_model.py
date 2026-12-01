from dataclasses import asdict, dataclass

import torch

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
    if size < 10 * MIB:
        return 0
    waste = -size % (2 * MIB)
    return waste if waste <= MIB else 0


# make ModelShape from the list of typed fields
@dataclass
class ModelShape:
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
        return self.vocab * self.hidden

    @property
    def activation_bytes_per_token_layer(self):
        q, kv = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        values = 6 * self.hidden + 4 * q + 4 * kv + 4 * self.intermediate + 2 * self.n_heads + self.n_kv_heads + 2
        return 4 * values

    @property
    def activation_bytes_per_token_layer_bf16(self):
        q, kv = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        norms = 4 * (2 * self.n_heads + self.n_kv_heads + 2)
        return 26 * self.hidden + 10 * q + 10 * kv + 8 * self.intermediate + norms

    @property
    def layer_matrix_params(self):
        q, kv = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        return 2 * self.hidden * q + 2 * self.hidden * kv + 3 * self.hidden * self.intermediate

    @property
    def rounding_bytes(self):
        q, kv = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        layer = 2 * block_waste(4 * self.hidden * q) + 2 * block_waste(4 * self.hidden * kv)
        layer += 3 * block_waste(4 * self.hidden * self.intermediate)
        return self.n_layers * layer + block_waste(4 * self.embed_params)


def shape_from_config(config):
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

    @property
    def after_load(self):
        return self.weights + self.rounding

    @property
    def between_steps(self):
        return self.weights + self.optimizer + self.workspace + 3 * self.rounding

    @property
    def phase_a(self):
        return self.between_steps + self.cast_cache + self.activations + self.logits

    @property
    def phase_b(self):
        return self.between_steps + self.grads + self.rounding + self.optimizer_temp

    @property
    def phase_c(self):
        return self.between_steps + self.grads + self.rounding + self.embed_grad_temp

    @property
    def phase_d(self):
        return self.between_steps + self.grads + self.rounding + self.recompute if self.recompute else 0

    @property
    def peak(self):
        return max(self.phase_a, self.phase_b, self.phase_c, self.phase_d)

    @property
    def peak_phase(self):
        phases = {"activations": self.phase_a, "optimizer_step": self.phase_b, "backward_end": self.phase_c,
                  "recompute": self.phase_d}
        return max(phases, key=phases.get)

    def as_dict(self):
        d = asdict(self)
        for k in ("after_load", "between_steps", "phase_a", "phase_b", "phase_c", "phase_d", "peak"):
            d[k] = getattr(self, k)
        return d

    def as_gib(self):
        return {k: round(v / GIB, 3) for k, v in self.as_dict().items()}


def is_validated(precision, optimizer, grad_ckpt):
    return (precision, optimizer, grad_ckpt) == ("fp32", "adamw", False)


def predict(shape, precision="fp32", optimizer="adamw", tokens=0, cuda=False, grad_ckpt=False):
    if cuda and optimizer != "adamw":
        raise NotImplementedError(f"the CUDA terms exist for adamw only, not {optimizer}")
    p = PRECISION[precision]
    o = OPTIMIZER[optimizer]
    n, bf16 = shape.n_params, precision == "bf16-autocast"
    layer = shape.activation_bytes_per_token_layer_bf16 if bf16 else shape.activation_bytes_per_token_layer
    saved = 4 * shape.hidden if grad_ckpt else layer
    cast_params = shape.embed_params + (0 if grad_ckpt else shape.n_layers * shape.layer_matrix_params)
    outside = (10 if bf16 else 12) * shape.hidden + 12
    grad_copies = 1 if bf16 else 2
    recompute = 0
    if grad_ckpt and tokens:
        recompute = tokens * (layer + 4 * shape.hidden) - p["grad"] * shape.layer_matrix_params
        recompute += p["cast_cache"] * shape.layer_matrix_params
        recompute += tokens * 2 * shape.intermediate * p["act"]
        recompute += p["grad"] * shape.embed_params if shape.tied_embeddings else 0
    return Prediction(
        weights=n * p["weight"],
        grads=n * p["grad"],
        optimizer=n * o["state"],
        optimizer_temp=n * o["temp"],
        cast_cache=cast_params * p["cast_cache"],
        embed_grad_temp=grad_copies * shape.embed_params * p["grad"] if shape.tied_embeddings else 0,
        activations=tokens * (shape.n_layers * saved + outside),
        logits=LOGITS_COPIES * tokens * shape.vocab * 4,
        workspace=CUBLAS_WORKSPACE if cuda else 0,
        rounding=shape.rounding_bytes if cuda else 0,
        recompute=recompute,
    )


def fits(prediction, gpu_bytes, context_bytes=0, margin_bytes=0):
    return prediction.peak + context_bytes + margin_bytes <= gpu_bytes
