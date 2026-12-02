import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
KEYS = {
    "T1": {"precision"},
    "T2": {"grad_ckpt"},
    "T3": {"grad_accum", "micro_batch"},
    "T4": {"optimizer"},
    "TF32": {"allow_tf32"},
    "LoRA": {"lora_rank", "lora_alpha"},
    "T5": {"parallel", "grad_accum"},
}
IGNORED = {"run_name", "out_dir"}


def load(run_dir):
    run_dir = Path(run_dir)
    return {
        "config": yaml.safe_load((run_dir / "config.yaml").read_text()),
        "summary": json.loads((run_dir / "summary.json").read_text()),
        "records": [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()],
    }


def group_of(techniques, rules):
    if len(techniques) > 1:
        return "precision"
    return next(g for g, members in rules["groups"].items() if techniques[0] in members)


def invalid_reasons(ref, run, techniques, rules):
    allowed = set().union(*(KEYS[t] for t in techniques))
    a, b = ref["config"], run["config"]
    different = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} - IGNORED
    reasons = [f"config key {k} differs" for k in sorted(different - allowed)]
    reasons += [f"the configs do not differ in {t}" for t in techniques if not different & KEYS[t]]
    for key in ("status", "git_commit", "git_dirty", "device", "n_params_loaded"):
        if ref["summary"].get(key) != run["summary"].get(key):
            reasons.append(f"{key} differs")
    if (ref["summary"]["data_meta"] or {}).get("sha256") != (run["summary"]["data_meta"] or {}).get("sha256"):
        reasons.append("the data differs")
    if rows_of_step(ref) != rows_of_step(run):
        reasons.append("the tokens of a step differ")
    for name, r in (("reference", ref), ("technique", run)):
        if r["summary"]["status"] != "ok":
            reasons.append(f"the {name} run is not ok")
        if r["summary"].get("instrumented"):
            reasons.append(f"the {name} run is instrumented")
        for key in ("max_steps", "measure_from", "seed"):
            if r["config"][key] != rules[key]:
                reasons.append(f"{key} of the {name} run is not {rules[key]}")
        if len(r["records"]) != rules["max_steps"]:
            reasons.append(f"the {name} run has {len(r['records'])} steps")
    return reasons


def rows_of_step(r):
    return r["config"]["micro_batch"] * r["config"]["grad_accum"] * (r["summary"].get("world_size") or 1)


def percent(new, old):
    return 100 * abs(new / old - 1)


def compare(ref, run, techniques, rules):
    reasons = invalid_reasons(ref, run, techniques, rules)
    if reasons:
        return {"result": "invalid", "reasons": reasons}
    a, b = ref["records"], run["records"]
    steps = range(rules["measure_from"], rules["max_steps"])
    values = {
        "step0_loss": percent(b[0]["loss"], a[0]["loss"]),
        "step0_grad_norm": percent(b[0]["grad_norm"], a[0]["grad_norm"]),
        "per_step_loss": sum(percent(b[i]["loss"], a[i]["loss"]) for i in steps) / len(steps),
    }
    limits = rules["limits_percent"][group_of(techniques, rules)]
    failed = [k for k in limits if not values[k] <= limits[k]]
    return {"result": "fail" if failed else "pass", "failed": failed, "percent": values, "limits": limits}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("run")
    ap.add_argument("technique", help="T1, T2, ... or a combination such as T1+T2; NOISE for two equal runs")
    args = ap.parse_args(argv)
    rules = yaml.safe_load((ROOT / "configs" / "parity.yaml").read_text())
    techniques = [] if args.technique == "NOISE" else args.technique.split("+")
    ref, run = load(args.reference), load(args.run)
    if techniques:
        result = compare(ref, run, techniques, rules)
    else:
        result = noise(ref, run, rules)
    print(json.dumps(result, indent=2))
    return 0 if result["result"] in ("pass", "noise") else 1


def noise(ref, run, rules):
    reasons = [r for r in invalid_reasons(ref, run, ["T1"], rules) if r != "the configs do not differ in T1"]
    if ref["config"]["precision"] != run["config"]["precision"]:
        reasons.append("config key precision differs")
    if reasons:
        return {"result": "invalid", "reasons": reasons}
    diffs = [percent(y["loss"], x["loss"]) for x, y in zip(ref["records"], run["records"])]
    return {"result": "noise", "max_percent": max(diffs), "mean_percent": sum(diffs) / len(diffs)}


if __name__ == "__main__":
    sys.exit(main())
