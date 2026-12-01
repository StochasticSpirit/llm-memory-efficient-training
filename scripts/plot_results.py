import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GIB = 2**30
ROOT = Path(__file__).resolve().parents[1] / "results"
M2, M3, OUT = ROOT / "2026-12-01_baseline_oom", ROOT / "2026-12-02_m3", ROOT / "plots"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
COLOR = {"Baseline": "#2a78d6", "T1": "#eb6834", "T2": "#1baf7a", "T1+T2": "#eda100"}
MARK = {"Baseline": "o", "T1": "s", "T2": "^", "T1+T2": "D"}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "legend.frameon": False})


def load(run):
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    return json.loads((run / "summary.json").read_text()), records


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def baseline_memory():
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
    name = name.lower()
    for word, label in (("flash", "Attention"), ("attention", "Attention"), ("fmha", "Attention"), ("gemm", "Matmul"), ("cutlass", "Matmul"),
                        ("multi_tensor", "Optimizer and clip"), ("softmax", "Loss"), ("nll", "Loss")):
        if word in name:
            return label
    return "Elementwise, norm, copy"


def kernels():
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


def main():
    baseline_memory()
    bars(lambda s: s["measured"]["peak_allocated_bytes"] / GIB, "Peak memory (GiB)", "GiB", "2_peak_memory", "{:.1f}")
    bars(lambda s: s["measured"]["tokens_per_s_median"], "Throughput (tokens per second, median of one run)", "tokens/s",
         "3_throughput", "{:,.0f}")
    blind()
    kernels()
    loss_curves()
    snapshot()
    print(*sorted(p.name for p in OUT.glob("*.png")), sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
