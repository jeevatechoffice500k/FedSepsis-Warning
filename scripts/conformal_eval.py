"""Patient-level conformal sensitivity guarantee: does it hold inside the federation and
at a new hospital?

Uses the saved cal/test scores of each model (no retraining). Each repeat redraws a
random 50/50 patient-level cal/test split at every hospital.

A. Inside the federation (model trained on both hospitals):
   local      each hospital calibrates on its own patients
   federated  the server pools both hospitals' score histograms
B. New hospital (leave-one-hospital-out): the model and the calibration come from the
   source hospital only, the test patients from the other one.
   source_only     the federation's threshold, no labels from the new hospital
   new_k           only k labelled septic patients from the new hospital
   min_source_new  the lower (safer) of the two thresholds
   new_full        all of the new hospital's calibration patients (reference)

Usage: python scripts/conformal_eval.py [--repeats 500] [--model fedavg]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.conformal.patient import (HospitalScores, client_histogram, exact_threshold,  # noqa: E402
                                   federated_threshold)

EXP = ROOT / "experiments"


def load(model: str) -> dict:
    s = pd.read_parquet(EXP / model / "scores_cal_test.parquet")
    return {h: HospitalScores(s, h) for h in ("A", "B")}


def summarise(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    keys = ["part", "model", "method", "k", "alpha", "calibrated_on", "tested_on"]
    g = df.groupby(keys, dropna=False)
    out = g.agg(coverage_mean=("coverage", "mean"),
                coverage_p05=("coverage", lambda x: x.quantile(0.05)),
                below_target=("below", "mean"),
                alarms_per_patient_day=("alarms_per_patient_day", "mean"),
                nonseptic_alarmed=("nonseptic_alarmed", "mean"),
                threshold_median=("t", "median"),
                n_septic_test=("n_septic_test", "mean")).reset_index()
    out["target"] = 1 - out["alpha"]
    out["valid"] = out["coverage_mean"] >= out["target"] - 0.005
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=500)
    ap.add_argument("--model", default="fedavg", help="model trained on both hospitals")
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.2])
    ap.add_argument("--ks", nargs="+", type=int, default=[10, 20, 50])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "conformal_patient_seed0.csv"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []

    def rec(part, model, method, alpha, cal_on, test_on, t, ev, k=np.nan):
        rows.append(dict(part=part, model=model, method=method, k=k, alpha=alpha,
                         calibrated_on=cal_on, tested_on=test_on, t=t,
                         below=ev["coverage"] < 1 - alpha, **ev))

    # ---- A. inside the federation ---------------------------------------------------
    H = load(args.model)
    for _ in range(args.repeats):
        sp = {h: H[h].split(rng) for h in H}
        for a in args.alphas:
            hist = [client_histogram(H[h].septic_scores(sp[h][0])) for h in H]
            t_fed = federated_threshold(hist, a)
            for h in H:
                t_loc = exact_threshold(H[h].septic_scores(sp[h][0]), a)
                rec("A in federation", args.model, "local", a, h, h, t_loc, H[h].evaluate(t_loc, sp[h][1]))
                rec("A in federation", args.model, "federated", a, "A+B", h, t_fed, H[h].evaluate(t_fed, sp[h][1]))

    # ---- B. new hospital ----------------------------------------------------------------
    for src, new in (("A", "B"), ("B", "A")):
        model = f"local_{src}"
        L = load(model)
        for _ in range(args.repeats):
            cal_s, _ = L[src].split(rng)
            cal_n, test_n = L[new].split(rng)
            src_scores = L[src].septic_scores(cal_s)
            new_scores = L[new].septic_scores(cal_n)
            for a in args.alphas:
                t_src = federated_threshold([client_histogram(src_scores)], a)
                rec("B new hospital", model, "source_only", a, src, new, t_src, L[new].evaluate(t_src, test_n))
                t_full = exact_threshold(new_scores, a)
                rec("B new hospital", model, "new_full", a, new, new, t_full, L[new].evaluate(t_full, test_n))
                for k in args.ks:
                    pick = rng.choice(new_scores, size=min(k, len(new_scores)), replace=False)
                    t_k = exact_threshold(pick, a)
                    rec("B new hospital", model, "new_k", a, new, new, t_k, L[new].evaluate(t_k, test_n), k)
                    t_min = min(t_src, t_k)
                    rec("B new hospital", model, "min_source_new", a, f"{src}+{new}", new, t_min,
                        L[new].evaluate(t_min, test_n), k)

    out = summarise(rows)
    out.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    cols = ["model", "method", "k", "alpha", "calibrated_on", "tested_on", "coverage_mean",
            "coverage_p05", "below_target", "alarms_per_patient_day", "nonseptic_alarmed", "valid"]
    for part, g in out.groupby("part"):
        print(f"\n=== {part} ===")
        print(g[cols].round(3).to_string(index=False))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
