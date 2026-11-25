"""DP tuning sweep on the GPU.

Stage 1: try several settings at epsilon = 8.
Stage 2: rerun the best setting at epsilon = 3 and 1.
The best setting is picked by client validation AUPRC (early-stop patients), never by test.

Usage:  python scripts/dp_sweep.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# name: (batch_patients, lr, rounds, local_steps, clip)
STAGE1 = {
    # ~1 min fixed overhead per round, so fewer rounds with more local steps
    "dpt_b1024_lr1e-3_r15": (1024, 1e-3, 15, 40, 1.0),
    "dpt_b1024_lr3e-3_r15": (1024, 3e-3, 15, 40, 1.0),
    "dpt_b1024_lr3e-3_r10": (1024, 3e-3, 10, 40, 1.0),
}


def run(name, eps, cfg):
    b, lr, rounds, steps, clip = cfg
    cmd = [PY, str(ROOT / "scripts" / "run_federated.py"), "--name", name, "--dp",
           "--epsilon", str(eps), "--clip", str(clip), "--batch_patients", str(b),
           "--lr", str(lr), "--rounds", str(rounds), "--local_steps", str(steps),
           "--device", "cuda"]
    print(f"=== {name} (eps={eps}) ===", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    info = json.load(open(ROOT / "experiments" / name / "run.json"))
    return info["val_history"][str(info["best_round"])]["val_auprc"] \
        if str(info["best_round"]) in info["val_history"] else \
        info["val_history"][info["best_round"]]["val_auprc"]


def main():
    scores = {n: run(n, 8.0, c) for n, c in STAGE1.items()}
    for n, s in scores.items():
        print(f"stage1 {n}: best val AUPRC {s:.4f}", flush=True)
    best = max(scores, key=scores.get)
    print(f"chosen setting: {best}", flush=True)
    for eps in (3.0, 1.0):
        run(best.replace("dpt_", f"dpt_eps{eps:g}_"), eps, STAGE1[best])
    json.dump({"stage1_val_auprc": scores, "chosen": best},
              open(ROOT / "results" / "dp_sweep_choice.json", "w"), indent=1)


if __name__ == "__main__":
    main()
