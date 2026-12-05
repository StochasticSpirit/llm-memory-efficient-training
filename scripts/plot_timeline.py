"""Draw one training step of DDP and ZeRO-3 from the Nsight Systems traces.

Export each trace to SQLite first::

    nsys export --type sqlite --output nsys_ddp.sqlite nsys_ddp.nsys-rep

Then run ``python scripts/plot_timeline.py nsys_ddp.sqlite nsys_zero3.sqlite``.
The chart goes to ``results/plots/15_t5_timeline.png``.
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from plot_results import INK, MUTED, OUT, save  # noqa: E402

PHASES = {"forward": "#2a78d6", "backward": "#eb6834", "clip": "#c3c2b7", "optimizer_step": "#1baf7a"}
NCCL = "#6250d6"


def one_step(db, step):
    """Read the phase ranges and the kernels of one step of GPU 0 from a trace.

    Args:
        db: Path of the SQLite export.
        step: The step number.

    Returns:
        A tuple ``(start, end, phases, kernels)``. The times are in nanoseconds.
    """
    con = sqlite3.connect(db)
    pid = con.execute("select min(globalTid >> 24 & 16777215) from NVTX_EVENTS where text = 'forward'").fetchone()[0]
    ranges = con.execute("select text, start, end from NVTX_EVENTS where text in ('forward', 'backward', 'clip', "
                         "'optimizer_step') and (globalTid >> 24 & 16777215) = ? order by start", (pid,)).fetchall()
    steps = [r for r in ranges if r[0] == "forward"]
    t0, t1 = steps[step][1], steps[step + 1][1]
    phases = [r for r in ranges if t0 <= r[1] < t1]
    kernels = con.execute(
        "select s.value, k.start, k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName = s.id "
        "where (k.globalPid >> 24 & 16777215) = ? and k.end > ? and k.start < ? order by k.start", (pid, t0, t1)).fetchall()
    return t0, t1, phases, kernels


def union(intervals):
    """Merge overlapping ``[start, end]`` intervals and return them in order."""
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def exposed(nccl, compute):
    """Return the NCCL time that no compute kernel overlaps.

    Args:
        nccl: Merged intervals of the NCCL kernels.
        compute: Merged intervals of the compute kernels.
    """
    covered = sum(max(0, min(e, ce) - max(s, cs)) for s, e in nccl for cs, ce in compute)
    return sum(e - s for s, e in nccl) - covered


def draw(ax, db, title, step):
    """Draw the phases, the compute kernels and the NCCL kernels of one step on one axis."""
    t0, t1, phases, kernels = one_step(db, step)
    ms = lambda t: (t - t0) / 1e6  # noqa: E731
    lanes = {"Phase (CPU range)": 2, "Compute kernels": 1, "NCCL kernels": 0}
    for name, start, end in phases:
        ax.broken_barh([(ms(start), ms(end) - ms(start))], (1.6, 0.8), color=PHASES[name])
        if ms(end) - ms(start) > 40:
            ax.text((ms(start) + ms(end)) / 2, 2, name.replace("_", " "), ha="center", va="center", fontsize=9, color="white")
    nccl = [(ms(s), ms(e) - ms(s)) for n, s, e in kernels if "nccl" in n.lower()]
    compute = [(ms(s), ms(e) - ms(s)) for n, s, e in kernels if "nccl" not in n.lower()]
    ax.broken_barh(compute, (0.6, 0.8), color=INK)
    ax.broken_barh(nccl, (-0.4, 0.8), color=NCCL)
    busy = sum(w for _, w in nccl)
    hidden = exposed(union([(s, s + w) for s, w in nccl]), union([(s, s + w) for s, w in compute]))
    ax.set_yticks(list(lanes.values()), list(lanes))
    ax.set_xlim(0, ms(t1))
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{title}: step {step}, {ms(t1):.0f} ms; NCCL kernels {busy:.0f} ms, of which {hidden:.0f} ms not hidden by compute", loc="left", fontsize=11)


def main(argv=None):
    """Read the command line and draw the chart for DDP and ZeRO-3."""
    ap = argparse.ArgumentParser()
    ap.add_argument("ddp")
    ap.add_argument("zero3")
    ap.add_argument("--step", type=int, default=5)
    args = ap.parse_args(argv)
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    draw(axes[0], args.ddp, "DDP", args.step)
    draw(axes[1], args.zero3, "ZeRO-3", args.step)
    axes[1].set_xlabel("Milliseconds from the start of the step (GPU 0)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in PHASES.values()] + [plt.Rectangle((0, 0), 1, 1, color=NCCL)]
    fig.legend(handles, [p.replace("_", " ") for p in PHASES] + ["NCCL"], ncols=5, loc="lower center",
               bbox_to_anchor=(0.5, -0.05), fontsize=9)
    fig.suptitle("Qwen3-0.6B, fp32, two L4 GPUs: one step from the Nsight Systems trace", x=0.06, ha="left", y=1.0,
                 color=MUTED)
    save(fig, "15_t5_timeline")
    print(OUT / "15_t5_timeline.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
