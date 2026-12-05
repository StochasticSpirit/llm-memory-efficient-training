"""Make the charts of the report from the files in ``results/``.

Run it with ``python scripts/plot_results.py``. The PNG files go to ``results/plots/``.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GIB = 2**30
ROOT = Path(__file__).resolve().parents[1] / "results"
M2, M3, M4, OUT = ROOT / "2026-12-01_baseline_oom", ROOT / "2026-12-02_m3", ROOT / "2026-12-02_m4", ROOT / "plots"
M6 = ROOT / "2026-12-02_m6" / "m6_t5"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
COLOR = {"Baseline": "#2a78d6", "T1": "#eb6834", "T2": "#1baf7a", "T1+T2": "#eda100"}
ALL = {**COLOR, "T4": "#e87ba4", "T1+T2+T4": "#008300", "LoRA": "#6250d6"}
MARK = {"Baseline": "o", "T1": "s", "T2": "^", "T1+T2": "D"}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "legend.frameon": False})


def load(run):
    """Return the summary and the per-step records of a run directory."""
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    return json.loads((run / "summary.json").read_text()), records


def save(fig, name):
    """Save a figure as a PNG file in ``results/plots/`` and close it."""
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def baseline_memory():
    """Chart 1: the peak of the fp32 baseline against the tokens of a step, for each model."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for model, color, marker in (("0.6B", "#2a78d6", "o"), ("1.7B", "#eb6834", "s"), ("4B", "#1baf7a", "^")):
        points = {}
        for run in M2.glob(f"Qwen3-{model}_*"):
            s, _ = load(run) if (run / "metrics.jsonl").exists() else ({"status": "oom"}, [])
            if s["status"] == "ok":
                seq, batch = (int(x[1:]) for x in run.name.split("_")[1:])
                points[seq * batch] = s["measured"]["peak_allocated_bytes"] / GIB
        xs = sorted(points)
        ax.plot(xs, [points[x] for x in xs], color=color, marker=marker, lw=2, ms=8, label=f"Qwen3-{model}")
        ax.annotate(f"{model}", (xs[-1], points[xs[-1]]), xytext=(8, 0), textcoords="offset points", va="center")
    ax.axhline(94.97, color=MUTED, lw=1, ls="--")
    ax.text(512, 96, "GPU memory 94.97 GiB", color=MUTED)
    ax.set(xscale="log", xlabel="Tokens per step", ylabel="Peak allocated (GiB)", ylim=(0, 104))
    ax.set_xticks([512, 1024, 2048, 4096, 8192, 16384], ["512", "1k", "2k", "4k", "8k", "16k"])
    ax.minorticks_off()
    ax.set_title("fp32 baseline: the peak depends on the tokens of a step", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(0, 0.75))
    save(fig, "1_baseline_memory")


def memory_runs():
    """Return the summaries of the mixed precision and checkpointing runs, with their baseline runs."""
    out = {}
    for run in (M3 / "m3_memory").glob("*_r1"):
        model, _, batch, technique, _ = run.name.split("_")
        out[model, int(batch[1:]), technique.replace("T1T2", "T1+T2")] = load(run)[0]
    for model, batch in {k[:2] for k in out}:
        s = json.loads((M2 / f"Qwen3-{model}_s1024_b{batch}" / "summary.json").read_text())
        if s["status"] == "ok":
            out[model, batch, "Baseline"] = s
    return out


def bars(value, title, unit, name, fmt):
    """Draw one bar chart for each model with one bar for each technique.

    Args:
        value: A function that returns the value from a summary.
        title: The chart title.
        unit: The y-axis label.
        name: The file name.
        fmt: The format of the value labels.
    """
    runs = memory_runs()
    points = [("0.6B", 16), ("1.7B", 8), ("4B", 2)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=False)
    for ax, (model, batch) in zip(axes, points):
        for i, technique in enumerate(COLOR):
            v = value(runs[model, batch, technique])
            ax.bar(i, v, width=0.62, color=COLOR[technique])
            ax.text(i, v, fmt.format(v), ha="center", va="bottom")
        ax.set_xticks(range(4), list(COLOR))
        ax.set_title(f"Qwen3-{model}, {batch} × 1024 tokens", fontsize=11, loc="left")
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.12)
    axes[0].set_ylabel(unit)
    fig.suptitle(title, x=0.07, ha="left", y=1.02)
    save(fig, name)


def blind():
    """Chart 4: the error of the blind predictions for mixed precision and checkpointing."""
    runs = memory_runs()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for technique in ("T1", "T2", "T1+T2"):
        for i, (model, batch) in enumerate(sorted({k[:2] for k in runs})):
            s = runs[model, batch, technique]
            error = 100 * (s["prediction_bytes"]["peak"] / s["measured"]["peak_allocated_bytes"] - 1)
            x = i + {"T1": -0.18, "T2": 0, "T1+T2": 0.18}[technique]
            ax.plot(x, error, MARK[technique], color=COLOR[technique], ms=9, label=technique if i == 0 else None)
            if abs(error) > 0.45:
                ax.annotate(f"{error:+.1f}%", (x, error), xytext=(8, -3), textcoords="offset points")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(6), [f"{m}\nbatch {b}" for m, b in sorted({k[:2] for k in runs})])
    ax.set(ylabel="Predicted / measured − 1 (%)", ylim=(-6, 3))
    ax.set_title("Blind test: T1 and T2 within 0.2%, T1+T2 up to 5.1% off", loc="left")
    ax.legend(loc="lower right", ncols=3)
    save(fig, "4_blind_predictions")


def kind(name):
    """Return the group of a GPU kernel from its name: matmul, attention, loss, optimizer or other."""
    name = name.lower()
    for word, label in (("flash", "Attention"), ("attention", "Attention"), ("fmha", "Attention"), ("gemm", "Matmul"), ("cutlass", "Matmul"),
                        ("multi_tensor", "Optimizer and clip"), ("softmax", "Loss"), ("nll", "Loss")):
        if word in name:
            return label
    return "Elementwise, norm, copy"


def kernels():
    """Chart 5: the GPU kernel time of one step for each group of kernels."""
    order = {"Matmul": "#2a78d6", "Attention": "#eb6834", "Elementwise, norm, copy": "#1baf7a",
             "Optimizer and clip": "#eda100", "Loss": "#e87ba4"}
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for y, (run, label) in enumerate((("profile_T2", "T2"), ("profile_T1", "T1"), ("profile_base", "Baseline"))):
        left, totals = 0, dict.fromkeys(order, 0)
        for k in json.loads((M3 / run / "profile" / "kernels.json").read_text()):
            totals[kind(k["name"])] += k["total_us"] / 3000
        for part, color in order.items():
            ax.barh(y, totals[part], left=left, height=0.55, color=color, edgecolor="#fcfcfb", lw=2,
                    label=part if y == 0 else None)
            if totals[part] > 8:
                ax.text(left + totals[part] / 2, y, f"{totals[part]:.0f}", ha="center", va="center",
                        color="#0b0b0b" if color == "#eda100" else "#ffffff")
            left += totals[part]
        ax.text(left + 1.5, y, f"{left:.0f} ms", va="center")
    ax.set_yticks(range(3), ["T2", "T1", "Baseline"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("GPU kernel time for one step (ms), Qwen3-0.6B, 1,024 tokens, profiled run")
    ax.set_title("Where the GPU time goes", loc="left", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=5, fontsize=9, handlelength=1, columnspacing=1)
    ax.margins(x=0.1)
    save(fig, "5_kernel_time")


def loss_curves():
    """Chart 6: the loss curves of each technique and their difference from the baseline."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, height_ratios=(3, 2))
    curves = {t: [r["loss"] for r in load(M3 / "m3_parity" / f"{n}_r1")[1]]
              for t, n in (("Baseline", "baseline"), ("T1", "T1"), ("T2", "T2"), ("T1+T2", "T1T2"))}
    for t, y in curves.items():
        dash = {"Baseline": "-", "T1": "-", "T2": (0, (2, 2)), "T1+T2": (0, (2, 2))}[t]
        axes[0].plot(y, color=COLOR[t], lw=2, ls=dash, label=t)
        if t != "Baseline":
            axes[1].plot([100 * (a / b - 1) for a, b in zip(y, curves["Baseline"])], color=COLOR[t], lw=2, ls=dash)
    for ax in axes:
        ax.axvspan(0, 9.5, color="#f0efec", zorder=0)
    axes[0].set(ylabel="Loss")
    axes[0].text(0.2, axes[0].get_ylim()[0] + 0.01, "steps 0 to 9 are not in the per-step check", color=MUTED, fontsize=9)
    axes[1].set(xlabel="Step", ylabel="Difference from\nthe baseline (%)")
    axes[0].set_title("Loss at equal tokens, Qwen3-0.6B (first repeat)", loc="left")
    axes[0].legend(ncols=4, loc="upper right")
    save(fig, "6_loss_curves")


def snapshot():
    """Chart 7: the memory at the peak, grouped by code line, from the memory snapshot."""
    names = {"train.py:217 train_step": "Adam m and v (and other step tensors)", "modeling_utils.py:3710 to": "Weights",
             "unknown": "No Python line (backward, C++)", "modeling_qwen3.py:81 forward": "MLP (modeling_qwen3.py:81)",
             "loss_utils.py:40 fixed_cross_entropy": "Loss (loss_utils.py:40)",
             "modeling_qwen3.py:62 forward": "Norms (modeling_qwen3.py:62)"}
    rows = json.loads((M3 / "snapshot" / "memory_peak.json").read_text())["by_site"]
    top = rows[:6]
    values = [r["bytes"] / GIB for r in top] + [sum(r["bytes"] for r in rows[6:]) / GIB]
    labels = [names.get(r["site"], r["site"]) for r in top] + ["All other lines"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(range(7), values, height=0.6, color=COLOR["Baseline"])
    for i, v in enumerate(values):
        ax.text(v + 0.04, i, f"{v:.2f}", va="center")
    ax.set_yticks(range(7), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("GiB at the peak")
    ax.set_title(f"Memory at the peak by code line: {sum(values):.2f} GiB (0.6B, 1,024 tokens)", loc="left")
    save(fig, "7_snapshot_peak")


def all_runs():
    """Return the summaries of all single-GPU technique runs, with their baseline runs."""
    runs = memory_runs()
    for folder in ("m4_memory", "m4_lora"):
        for run in (M4 / folder).glob("*_r1"):
            if run.name.count("_") != 4:
                continue
            model, _, batch, technique, _ = run.name.split("_")
            if "x1" in batch and technique != "LoRAT1T2":
                runs[model, int(batch[1:].split("x")[0]), technique.replace("T1T2T4", "T1+T2+T4").replace("T1T2", "T1+T2")] = load(run)[0]
    return runs


def all_bars(value, title, unit, name, fmt):
    """Draw one bar chart for each model with one bar for each of the seven configurations.

    Args:
        value: A function that returns the value from a summary.
        title: The chart title.
        unit: The y-axis label.
        name: The file name.
        fmt: The format of the value labels.
    """
    runs = all_runs()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, (model, batch) in zip(axes, [("0.6B", 16), ("1.7B", 8), ("4B", 2)]):
        for i, technique in enumerate(ALL):
            s = runs[model, batch, technique]
            v = value(s)
            ax.bar(i, v, width=0.7, color=ALL[technique], edgecolor="#fcfcfb", lw=2)
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(ALL)), list(ALL), rotation=40, ha="right")
        ax.set_title(f"Qwen3-{model}, {batch} × 1024 tokens", fontsize=11, loc="left")
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.12)
    axes[0].set_ylabel(unit)
    fig.suptitle(title, x=0.06, ha="left", y=1.0)
    save(fig, name)


def blind_all():
    """Chart 10: the error of all single-GPU blind predictions, with the failed points marked."""
    import csv

    def error(s):
        return 100 * (s["prediction_bytes"]["peak"] / s["measured"]["peak_allocated_bytes"] - 1)

    groups = {}
    for run in (M3 / "m3_memory").glob("*_r1"):
        t = run.name.split("_")[3].replace("T1T2", "T1+T2 (first model)")
        s = load(run)[0]
        old = {r["model"] + str(r["tokens_per_step"]) + r["configuration"]: float(r["predicted_peak_bytes"])
               for r in csv.DictReader((ROOT / "predictions" / "2026-12-02_t1_t2.csv").open())}
        model, _, batch, technique, _ = run.name.split("_")
        p = old[model + str(1024 * int(batch[1:])) + technique.replace("T1T2", "T1+T2")]
        groups.setdefault(t, []).append(100 * (p / s["measured"]["peak_allocated_bytes"] - 1))
    for folder in ("m4_memory", "m4_lora"):
        for run in (M4 / folder).glob("*_r1"):
            s = load(run)[0]
            if s["status"] != "ok":
                continue
            t = run.name.split("_")[-2].replace("T1T2T4", "T1+T2+T4").replace("LoRAT1T2", "LoRA+T1+T2 (first model)")
            t = t.replace("T1T2", "T1+T2 (corrected)").replace("LoRA_", "LoRA")
            if run.name.startswith("LoRA_"):
                t = "LoRA"
            groups.setdefault(t, []).append(error(s))
    order = ["T1", "T2", "T1+T2 (first model)", "T1+T2 (corrected)", "T3", "T4", "T1+T2+T4", "LoRA", "LoRA+T1+T2 (first model)"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, t in enumerate(order):
        failed = "first model" in t
        ys = groups[t]
        ax.plot([i] * len(ys), ys, "o", ms=8, mfc="none" if failed else "#2a78d6", mec="#e34948" if failed else "#2a78d6",
                mew=2)
        ax.text(i, max(ys) + 0.35, f"n={len(ys)}", ha="center", fontsize=9, color=MUTED)
    ax.axhline(0, color=MUTED, lw=1)
    ax.axhspan(-0.5, 0.5, color="#f0efec", zorder=0)
    ax.set_xticks(range(len(order)), [t.replace(" (", "\n(") for t in order], fontsize=9)
    ax.set(ylabel="Predicted / measured − 1 (%)", ylim=(-6, 6))
    ax.set_title("Blind predictions before each GPU session: filled = passed, open red = failed", loc="left")
    ax.text(len(order) - 0.6, 0.6, "±0.5%", color=MUTED, fontsize=9, ha="right")
    save(fig, "10_blind_all")


def samples():
    """Chart 11: GPU power and memory over time for fp32 and bf16."""
    import csv
    from datetime import datetime

    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    for name, label, color in (("samples_base", "Baseline (fp32)", COLOR["Baseline"]), ("samples_T1", "T1 (bf16)", COLOR["T1"])):
        rows = [r for r in csv.reader((M4 / name / "gpu_samples.csv").open()) if r and r[0][0].isdigit()]
        t0 = datetime.strptime(rows[0][0], "%Y/%m/%d %H:%M:%S.%f")
        t = [(datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f") - t0).total_seconds() for r in rows]
        axes[0].plot(t, [float(r[3]) for r in rows], color=color, lw=1.5, label=label)
        axes[1].plot(t, [float(r[4]) / 1024 for r in rows], color=color, lw=1.5)
    axes[0].set(ylabel="Power (W)")
    axes[1].set(ylabel="GPU memory used (GiB)", xlabel="Seconds from the start of the run")
    axes[0].legend(ncols=2, loc="lower right")
    axes[0].set_title("60 steps of Qwen3-0.6B, 16 × 1024 tokens: T1 ends in less than half the time", loc="left")
    save(fig, "11_gpu_samples")


T5 = {"1 GPU\n(accum 2)": "ref", "DDP": "ddp", "ZeRO-1": "zero1", "ZeRO-2": "zero2", "ZeRO-3": "zero3"}
PART = {"Weights": "#2a78d6", "Gradients kept": "#eb6834", "AdamW states": "#1baf7a", "Activations + logits": "#eda100",
        "Other": "#6250d6"}
L4 = 22.03


def t5_prediction(run):
    """Return the summary of a two-GPU run and its prediction from the current rules."""
    import yaml

    from membudget import memory_model as mm, parallel

    s, cfg = load(run)[0], yaml.safe_load((run / "config.yaml").read_text())
    return s, parallel.predict(mm.ModelShape(**s["shape"]), cfg, s["world_size"], cfg["micro_batch"] * cfg["seq_len"], True)


def t5_memory():
    """Chart 12: the memory of each GPU for DDP and ZeRO, in parts, with the measured peak."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (label, mode) in enumerate(T5.items()):
        s, p = t5_prediction(M6 / f"par_{mode}_r1_r1")
        parts = {"Weights": p.weights, "Gradients kept": p.accumulated, "AdamW states": p.optimizer,
                 "Activations + logits": p.activations + p.logits}
        parts["Other"] = p.peak - sum(parts.values())
        bottom = 0
        for name, value in parts.items():
            ax.bar(i, value / GIB, bottom=bottom, width=0.62, color=PART[name], edgecolor="#fcfcfb", lw=2,
                   label=name if i == 0 else None)
            if value / GIB > 0.6:
                ax.text(i, bottom + value / GIB / 2, f"{value / GIB:.1f}", ha="center", va="center", fontsize=9, color="white")
            bottom += value / GIB
        measured = s["measured"]["peak_allocated_bytes"] / GIB
        ax.plot([i - 0.36, i + 0.36], [measured] * 2, color=INK, lw=2, label="Measured peak" if i == 0 else None)
        ax.text(i, bottom + 0.25, f"{measured:.2f} GiB", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(T5)), list(T5))
    ax.grid(axis="x", visible=False)
    ax.set(ylabel="GiB for each GPU", ylim=(0, 15.5))
    fig.legend(ncols=6, loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=9)
    ax.set_title("Qwen3-0.6B, fp32, 2 rows for each step: memory for each GPU (bars: model, line: measured)", loc="left",
                 fontsize=11)
    save(fig, "12_t5_memory")


def t5_speed():
    """Chart 13: the speed of two GPUs against one GPU, for a fixed batch and for a fixed batch per GPU."""
    import statistics

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [5, 3]})
    ax = axes[0]
    ref = [load(M6 / f"par_ref_r{r}_r1")[0]["measured"]["tokens_per_s_median"] for r in (1, 2, 3)]
    for i, (label, mode) in enumerate(T5.items()):
        values = [load(M6 / f"par_{mode}_r{r}_r1")[0]["measured"]["tokens_per_s_median"] / ref[r - 1] for r in (1, 2, 3)]
        median = statistics.median(values)
        ax.bar(i, median, width=0.62, color="#2a78d6" if mode != "ref" else "#c3c2b7", edgecolor="#fcfcfb", lw=2)
        ax.plot([i] * 3, values, "o", color=INK, ms=4)
        ax.text(i, median - 0.06, f"{median:.2f}×", ha="center", va="top", fontsize=10, color="white" if mode != "ref" else INK)
    ax.axhline(2, color=MUTED, lw=1, ls="--")
    ax.text(4.4, 2.03, "ideal 2×", ha="right", va="bottom", fontsize=9, color=MUTED)
    ax.set_xticks(range(len(T5)), list(T5))
    ax.set(ylabel="Speed against 1 GPU", ylim=(0, 2.3))
    ax.grid(axis="x", visible=False)
    ax.set_title("2 rows for each step (dots: 3 repeats)", loc="left", fontsize=11)
    ax = axes[1]
    one = load(M6 / "0.6B_p1_b2_r1")[0]["measured"]["tokens_per_s_median"]
    for i, (label, name) in enumerate((("1 GPU", "p1"), ("DDP", "ddp"), ("ZeRO-3", "zero3"))):
        v = load(M6 / f"0.6B_{name}_b2_r1")[0]["measured"]["tokens_per_s_median"] / one
        ax.bar(i, v, width=0.62, color="#2a78d6" if name != "p1" else "#c3c2b7", edgecolor="#fcfcfb", lw=2)
        ax.text(i, v - 0.06, f"{v:.2f}×", ha="center", va="top", fontsize=10, color="white" if name != "p1" else INK)
    ax.axhline(2, color=MUTED, lw=1, ls="--")
    ax.set_xticks(range(3), ["1 GPU", "DDP", "ZeRO-3"])
    ax.set(ylim=(0, 2.3))
    ax.grid(axis="x", visible=False)
    ax.set_title("2 rows on each GPU (one run)", loc="left", fontsize=11)
    fig.suptitle("Qwen3-0.6B, fp32, two L4 GPUs: tokens per second against one GPU", x=0.06, ha="left", y=1.0)
    save(fig, "13_t5_speed")


def t5_fit_1p7b():
    """Chart 14: the predicted peak of Qwen3-1.7B for each method against the memory of the L4."""
    fig, ax = plt.subplots(figsize=(9, 4.4))
    modes = {"1 GPU": "p1", "DDP": "ddp", "ZeRO-1": "zero1", "ZeRO-2": "zero2", "ZeRO-3": "zero3"}
    for j, (precision, color) in enumerate((("fp32", "#2a78d6"), ("T1T2", "#eb6834"))):
        for i, (label, mode) in enumerate(modes.items()):
            s, p = t5_prediction(M6 / f"1.7B_{mode}_{precision}_r1")
            x, v = i + (j - 0.5) * 0.36, p.peak / GIB
            ax.bar(x, v, width=0.34, color=color, edgecolor="#fcfcfb", lw=2,
                   label=("fp32" if precision == "fp32" else "T1 + T2") if i == 0 else None)
            if s["status"] == "oom" and v < L4:
                ax.text(x, v - 0.4, "OOM*", ha="center", va="top", fontsize=8.5, color="white")
                continue
            text = "OOM" if s["status"] == "oom" else f"ok\n{s['measured']['peak_allocated_bytes'] / GIB:.1f}"
            ax.text(x, v + 0.3, text, ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.axhline(L4, color="#e34948", lw=1.5)
    ax.text(4.75, L4 + 0.3, "L4: 22.03 GiB", color="#e34948", ha="right", fontsize=9)
    fig.text(0.07, -0.03, "* Predicted to fit, but OOM from fragmentation: 1.21 GiB was free, but in pieces.", fontsize=9,
             color=MUTED)
    ax.set_xticks(range(len(modes)), list(modes))
    ax.grid(axis="x", visible=False)
    ax.set(ylabel="Predicted peak for each GPU (GiB)", ylim=(0, 38))
    ax.legend(loc="upper right", ncols=2)
    ax.set_title("Qwen3-1.7B on two L4 GPUs: only ZeRO-3 fits (labels: result of the run, measured GiB)", loc="left",
                 fontsize=11)
    save(fig, "14_t5_1.7B")


def m5_boundary():
    """Chart 16: the largest batch of Qwen3-4B on one GPU for each technique."""
    m5 = ROOT / "2026-12-02_m5"
    rows = [("Baseline", None, 2, M2 / "Qwen3-4B_s1024_b2"), ("T4", "T4", 4, None), ("LoRA", "LoRA", 4, None),
            ("T1", "T1", 4, None), ("T2", "T2", 16, None), ("T1+T2", "T1T2", 16, None),
            ("T2+T4", "T2T4", 32, "x"), ("LoRA+T1+T2", "LoRAT1T2", 32, "x"), ("T1+T2+T4", "T1T2T4", 32, "x")]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, (label, tag, batch, where) in enumerate(rows):
        if where is None:
            run = m5 / "m5_boundary" / f"4B_s1024_b{batch}_{tag}_r1"
        elif where == "x":
            run = m5 / "m5_expandable" / f"4B_s1024_b{batch}_{tag}"
        else:
            run = where
        s = load(run)[0]
        color = "#c3c2b7" if label == "Baseline" else ("#eda100" if where == "x" else "#2a78d6")
        ax.barh(i, batch, height=0.62, color=color, edgecolor="#fcfcfb", lw=2)
        tps = s["measured"]["tokens_per_s_median"]
        ax.text(batch + 0.4, i, f"{batch} × 1024 tokens   {s['measured']['peak_allocated_bytes'] / GIB:.1f} GiB   {tps:,.0f} tokens/s",
                va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Largest batch that fits (rows of 1024 tokens)", xlim=(0, 56))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#c3c2b7", "#2a78d6", "#eda100")]
    fig.legend(handles, ["baseline (1 Dec)", "default allocator", "needs expandable segments"], loc="lower center", ncols=3,
               bbox_to_anchor=(0.5, -0.05), fontsize=9)
    ax.set_title("Qwen3-4B on one RTX PRO 6000 (94.97 GiB): the largest batch for each technique", loc="left", fontsize=11)
    save(fig, "16_m5_boundary")


def main():
    """Make all charts and print the file names."""
    baseline_memory()
    bars(lambda s: s["measured"]["peak_allocated_bytes"] / GIB, "Peak memory (GiB)", "GiB", "2_peak_memory", "{:.1f}")
    bars(lambda s: s["measured"]["tokens_per_s_median"], "Throughput (tokens per second, median of one run)", "tokens/s",
         "3_throughput", "{:,.0f}")
    blind()
    kernels()
    loss_curves()
    snapshot()
    all_bars(lambda s: s["measured"]["peak_allocated_bytes"] / GIB, "Peak memory (GiB), all techniques", "GiB",
             "8_peak_memory_all", "{:.1f}")
    all_bars(lambda s: s["measured"]["tokens_per_s_median"], "Throughput (tokens per second), all techniques", "tokens/s",
             "9_throughput_all", "{:,.0f}")
    blind_all()
    samples()
    t5_memory()
    t5_speed()
    t5_fit_1p7b()
    m5_boundary()
    print(*sorted(p.name for p in OUT.glob("*.png")), sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
