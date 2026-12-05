# llm-memory-efficient-training

Memory-efficient full fine-tuning of Qwen3 language models (0.6B, 1.7B and 4B parameters) on a fixed GPU memory budget.

This repository measures how much GPU memory each common memory technique saves, what it costs in speed, and is there any impact of using these techniques on the training result. It also contains an analytic memory model that predicts the peak memory of a training step before the step runs. Every prediction for a new experiment was committed before the GPU run, so the model was tested blind.


## Headline results

- **16 times the batch on the same GPU.** On one 95 GiB GPU, the plain fp32 baseline trains Qwen3-4B with at most 2 × 1,024 tokens per step. With mixed precision, activation checkpointing and 8-bit AdamW together, the same GPU trains 32 × 1,024 tokens per step, 16 times the batch, at 2.9 times the speed.
- **Two small GPUs can train a model that cannot be trained on a single GPU.** Qwen3-1.7B does not fit on one 22 GiB NVIDIA L4. With ZeRO-3 sharding over two L4 GPUs, it trains in full at 18.0 GiB per GPU.
- **The memory model predicts the peak.** On 33 baseline runs, the largest error is 0.024%. Over all GPU sessions, 66 of 89 blind predictions passed. Each failure showed a missing rule or memory fragmentation, and each one is documented.
- **No technique changed the training.** Every full fine-tuning technique passed a written parity check against the baseline loss and gradient norm.

## The problem

Full fine-tuning keeps four values for each parameter in fp32: the weight, the gradient and the two AdamW moments. That is 16 bytes per parameter before any activation is stored. Qwen3-4B has 4.02 billion parameters, so its fixed memory is 4.02 × 10⁹ × 16 bytes = 64.4 GB (59.9 GiB). The activations that the forward pass saves for the backward pass come on top, and they grow with every token in the step.

So the GPU memory, not the compute, decides which model you can train and how many tokens each step can hold. Each memory technique moves that limit, and each one has a price. This project measures both sides.

## Methods studied

| Method | What it changes | Memory it saves | What it costs |
|---|---|---|---|
| Mixed precision (bf16 autocast) | Matmuls run in bfloat16. Weights, gradients and optimizer states stay fp32. | About one third of the activations | 2 bytes per parameter for the bf16 weight copies; small numeric differences |
| Activation (gradient) checkpointing | Each layer keeps only its input. The backward pass computes the rest of the layer again. | Almost all activation memory of the layers | One extra forward pass, about 19% of the speed |
| Gradient accumulation | One optimizer step uses several small micro-batches. | Activation memory for a fixed batch | More, smaller kernels; the waiting gradients cost 4 bytes per parameter |
| 8-bit AdamW (bitsandbytes) | The two AdamW moments are stored as block-quantized 8-bit values. | Optimizer states from 8 to about 2 bytes per parameter | Quantization error in the update |
| Data parallel training and ZeRO stages 1, 2 and 3 (two GPUs) | Each GPU holds a share of the optimizer states (stage 1), also of the gradients (stage 2), and also of the weights (stage 3). | Per GPU: 16, 12, 10 and 8 bytes per parameter in theory | Communication between the GPUs |
| LoRA (reference only) | The base weights are frozen. A small low-rank update trains beside each projection. | Almost all gradient and optimizer memory | It is not a full fine-tune |

Two more parts make the results trustworthy:

- **The analytic memory model** (`src/membudget/memory_model.py`) counts the bytes of every part of a step and predicts the peak of five phases: the forward pass, the end of the forward pass, the end of the backward pass, the optimizer step and, with checkpointing, the recompute of one layer.
- **The parity check** (`scripts/check_parity.py`) compares each technique with its reference run over 40 steps: the step 0 loss, the step 0 gradient norm and the mean loss difference of steps 10 to 39. The limits were written before the first technique ran (`configs/parity.yaml`).

## Results at a glance

**Qwen3-0.6B on one GPU, 1 × 1,024 tokens per step:**

| Configuration | Peak memory | Change | Tokens/s | Parity |
|---|---|---|---|---|
| Baseline (fp32, AdamW) | 11.76 GiB | reference | 8,056 | reference |
| Mixed precision | 11.78 GiB | 0% | 14,884 | pass |
| Activation checkpointing | 10.11 GiB | −14% | 6,780 | pass |
| 8-bit AdamW | 8.47 GiB | −28% | 7,558 | pass |
| Mixed precision + checkpointing + 8-bit AdamW | 6.22 GiB | −47% | 8,896 | pass |
| LoRA, rank 16 | 6.89 GiB | −41% | 10,667 | not compared |

At this small batch the activations are small, so mixed precision saves no memory and only adds speed. The savings grow with the batch.

**Qwen3-4B on one GPU: the largest batch for each method** (`results/plots/16_m5_boundary.png`):

| Method | Largest batch (× 1,024 tokens) | Tokens/s |
|---|---|---|
| Baseline | 2 | 2,001 |
| 8-bit AdamW | 4 | 2,121 |
| Mixed precision | 4 | 6,444 |
| Activation checkpointing | 16 | 1,751 |
| Mixed precision + checkpointing | 16 | 5,807 |
| Mixed precision + checkpointing + 8-bit AdamW | 32 * | 5,760 |

\* Fits only with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Near 96% of the GPU, the free memory is in pieces, and one 18.55 GiB logits block cannot find a gap.

**Two GPUs, Qwen3-0.6B, fp32, 2 rows per step** (`results/plots/12_t5_memory.png`, `13_t5_speed.png`):

| Method | Memory per GPU | Speed against one GPU |
|---|---|---|
| One GPU, accumulation of 2 | 13.94 GiB | 1.00× |
| Data parallel (DDP) | 13.94 GiB | 1.72× |
| ZeRO stage 1 | 11.72 GiB (−16%) | 1.61× |
| ZeRO stage 2 | 10.61 GiB (−24%) | 1.72× |
| ZeRO stage 3 | 9.02 GiB (−35%) | 1.62× |

About 80% of the ZeRO-3 communication overlaps with the computation (`results/plots/15_t5_timeline.png`).

## How the project works

### The overall process

```mermaid
flowchart TD
    A[Write and test the code on a laptop CPU] --> B[Predict the peak memory of each new run]
    B --> C[Commit the code and the predictions]
    C --> D[Run the experiments on a rented GPU]
    D --> E[Copy the results back and stop the GPU]
    E --> F[Compare measured against predicted]
    F --> G{Prediction within 0.5%?}
    G -- yes --> H[Write the result and the chart]
    G -- no --> I[Find the missing rule or the fragmentation]
    I --> J[Correct the rule, test it on all earlier runs]
    J --> H
    H --> K[Commit the results with tests that read them]
```

The experiments ran in this order:

1. The baseline: a sweep of model size, sequence length and batch until out of memory, to fit and check the memory model.
2. Mixed precision and activation checkpointing, with the parity check and profiles.
3. Gradient accumulation, 8-bit AdamW and the LoRA reference.
4. The out-of-memory boundary of Qwen3-4B for each method.
5. Data parallel training and ZeRO stages 1, 2 and 3 on two GPUs.
6. A clean clone of the repository on the GPU machine, to repeat the baseline from scratch.

### Process of one GPU session

```mermaid
flowchart LR
    A[Start the VM] --> B[git pull] --> C[env_check.py and tests]
    C --> D[run_sweep.py in tmux]
    D --> E[Profiles and timelines]
    E --> F[Copy runs to the laptop]
    F --> G[Stop the VM]
```

We did not run any experiment from uncommitted code. We recorded the git commit of each run - any run with uncommitted changes is refused by the sweep runner.

### Process of one training run

```mermaid
flowchart LR
    A[config.yaml + overrides] --> B[Predict the memory]
    B --> C[Load data and model]
    C --> D[Steps: forward, backward, clip, optimizer step]
    D --> E[metrics.jsonl, one record per step]
    D --> F[summary.json: peak, speed, MFU, prediction error]
```

We record out-of-memory error as a result, not a crash: the run records the phase in which it failed and exits with code 3.

## Using the repository

### Install

Python 3.10 or newer. On Linux with an NVIDIA GPU:

```bash
git clone https://github.com/StochasticSpirit/llm-memory-efficient-training.git
cd llm-memory-efficient-training
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

On a Mac or a CPU-only machine, everything except 8-bit AdamW runs on the CPU, which is enough for the tests.

### Run the tests

```bash
python -m pytest -q
```

The tests use a tiny random model and random tokens on the CPU, and do not need any download. They include the two-process tests for data parallel training and ZeRO, and tests that read the committed GPU results.

### Prepare the data

```bash
python scripts/prepare_data.py
```

This writes `data/gsm8k_qwen3.npy`: the GSM8K training set (7,473 examples, 1,390,694 tokens) as one packed token stream, and a `.json` file with its SHA-256.

### Run one training job

```bash
python -m membudget.train --config configs/baseline_fp32.yaml micro_batch=4 precision=bf16-autocast grad_ckpt=true
```

Any config key can be set as `key=value`. The main keys:

| Key | Values | Meaning |
|---|---|---|
| `model_name` | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B` | The model from the Hugging Face Hub |
| `seq_len`, `micro_batch` | integers | Tokens per row and rows per micro-batch |
| `precision` | `fp32`, `bf16-autocast` | Mixed precision |
| `grad_ckpt` | `true`, `false` | Activation checkpointing |
| `grad_accum` | integer | Micro-batches per optimizer step |
| `optimizer` | `adamw`, `adamw8bit` | 8-bit AdamW |
| `lora_rank` | `0` or the rank | LoRA reference |
| `parallel` | `none`, `ddp`, `zero1`, `zero2`, `zero3` | Two-GPU methods (use `torchrun`) |
| `profile`, `mem_snapshot`, `nvtx`, `gpu_samples` | `true`, `false` | Profiling tools |

Two GPUs:

```bash
torchrun --standalone --nproc_per_node=2 -m membudget.train --config configs/baseline_fp32.yaml parallel=zero3
```

Each run writes `config.yaml`, `env.json`, `metrics.jsonl` and `summary.json` to `runs/<run_name>/`.

### Predict memory before a run

```python
from transformers import AutoConfig
from membudget import memory_model as mm

shape = mm.shape_from_config(AutoConfig.from_pretrained("Qwen/Qwen3-4B"))
p = mm.predict(shape, "bf16-autocast", "adamw8bit", tokens=16 * 1024, cuda=True, grad_ckpt=True)
print(p.as_gib()["peak"], p.peak_phase)
```

### Run a sweep, check parity, make the charts

```bash
python scripts/run_sweep.py configs/m4_memory.yaml --max-minutes 60
python scripts/check_parity.py runs/m3_parity/baseline_r1 runs/m3_parity/T2_r1 T2
python scripts/plot_results.py
```

`scripts/bench_collectives.py` measures the link between two GPUs, and `scripts/env_check.py` checks a GPU machine before a session.

## Repository layout

```
src/membudget/     package: data, training loop, memory model, LoRA, two-GPU methods, metrics, profiling
scripts/           data preparation, sweep runner, parity check, collective benchmark, charts
configs/           base config, one sweep file per experiment, and the parity limits
tests/             CPU tests, two-process tests, and tests that read the committed GPU results
results/           summaries of every GPU run, blind predictions, and charts
```

## Hardware and software

| Item | Single-GPU work | Two-GPU work |
|---|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, 94.97 GiB | 2 × NVIDIA L4, 22.03 GiB each |
| Link | not applicable | PCIe through the host bridge, no NVLink; all-reduce 17.0 GB/s |
| Software | Python 3.12, PyTorch 2.14.1, transformers 5.20.2, bitsandbytes 0.50.2 | the same |

## Reproducibility

- `requirements.txt` pins every package.
- The data is fixed by its SHA-256, and every run records it.
- The data order is seeded, so that all methods taht we deploy see the same tokens in the same order.
- Every run records its git commit, also the sweep runner does not start with uncommitted changes. All 182 committed GPU runs came from clean commits.
- A clean clone on the GPU machine repeated the baseline: the same step 0 loss, a largest loss difference of 0.00072% over 20 steps, and the same peak memory to the byte.

## Limitations

- Two GPUs on one PCIe host bridge give one scaling point. More GPUs or a slower link would change the communication cost.
- Throughput is not compared between the two GPU types.
- The 4B boundary was measured in rows of 1,024 tokens. For the baseline, the peak depends only on the tokens per step; with the techniques, this was not tested at other sequence lengths.
- Model quality after fine-tuning is out of scope. The parity check shows only that each technique trains like the baseline.

## Short names used in the commits and configs

| Short name | Meaning |
|---|---|
| T1 | Mixed precision (bf16 autocast) |
| T2 | Activation (gradient) checkpointing |
| T3 | Gradient accumulation |
| T4 | 8-bit AdamW |
| T5 | Data parallel training and ZeRO stages 1, 2 and 3 on two GPUs |
| LoRA | Low-rank adapters, the reference row |
| TF32 | fp32 matmuls on tensor cores, a speed reference |
| M1 | Build the code and bring it up on the GPU |
| M2 | Baseline out-of-memory sweep and the memory model |
| M3 | Mixed precision and checkpointing experiments |
| M4 | Accumulation, 8-bit AdamW and LoRA experiments |
| M5 | The out-of-memory boundary of Qwen3-4B for each method |
| M6 | The two-GPU experiments |
| M7 | Charts, report and presentation |
| M8 | The clean-clone reproduction |

## License

MIT. See [LICENSE](LICENSE).
