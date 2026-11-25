"""Mean and 95% CI across model seeds for the 6-site conformal study (2-hour rule).

Each seed = new leave-one-site-out models + new random cal/test splits.
CI = t interval over seeds (n = 3 -> t = 4.30), so it reflects model + split variation.
Writes results/conformal_sites_min2_3seeds.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FILES = {"BiLSTM": {0: "conformal_sites_min2_seed0.csv", 1: "conformal_sites_min2_loso_s1_seed1.csv",
                    2: "conformal_sites_min2_loso_s2_seed2.csv"},
         "BiLSTM+XGB": {0: "conformal_sites_min2_loso_ens_seed0.csv", 1: "conformal_sites_min2_loso_ens_s1_seed1.csv",
                        2: "conformal_sites_min2_loso_ens_s2_seed2.csv"},
         "BiLSTM+XGB tuned": {0: "conformal_sites_min2_loso_enst_seed0.csv",
                              1: "conformal_sites_min2_loso_enst_s1_seed1.csv",
                              2: "conformal_sites_min2_loso_enst_s2_seed2.csv"}}
METRICS = ["coverage_mean", "below_target", "worst_site_coverage", "sites_below_target",
           "episodes_per_patient_day", "nonseptic_alarmed"]


def main() -> None:
    rows = []
    for model, fs in FILES.items():
        for seed, f in fs.items():
            d = pd.read_csv(R / f)
            d["k"] = d["k"].fillna(0).astype(int)
            rows.append(d.assign(model=model, seed=seed))
    d = pd.concat(rows)
    out = []
    for key, g in d.groupby(["model", "alpha", "method", "k"]):
        rec = dict(zip(["model", "alpha", "method", "k"], key), n_seeds=len(g))
        for m in METRICS:
            v = g[m].to_numpy(float)
            h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
            rec[m], rec[m + "_ci"] = v.mean(), h
        out.append(rec)
    s = pd.DataFrame(out)
    s.to_csv(R / "conformal_sites_min2_3seeds.csv", index=False)
    keep = s[s.k.isin([0, 10])]
    pd.set_option("display.width", 260)
    for a in sorted(s.alpha.unique()):
        print(f"\n=== target {1 - a:.0%}")
        t = keep[keep.alpha == a].copy()
        for m in METRICS:
            t[m] = t[m].map("{:.3f}".format) + " ±" + t[m + "_ci"].map("{:.3f}".format)
        print(t[["model", "method", "k", "n_seeds"] + METRICS].sort_values(["method", "model"]).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
