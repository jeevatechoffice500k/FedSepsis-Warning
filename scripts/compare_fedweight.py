"""FedWeight vs FedAvg (BiLSTM) vs the J1 ensemble at the left-out (new) site, 3 seeds.

Part 1: new-site discrimination. For each left-out site, AUROC/AUPRC on its test patients
        (first 72 h, pre-onset hours), from the leave-one-site-out models.
Part 2: new-site conformal results (2-hour rule) from scripts/conformal_sites.py outputs:
        the naive federated threshold and our robust thresholds applied to each model.
Writes results/fedweight_new_site_auroc.csv and results/fedweight_conformal_3seeds.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.sites import SITES  # noqa: E402
from src.eval.metrics import restrict_hours  # noqa: E402

E, R = ROOT / "experiments", ROOT / "results"
MODELS = {"FedAvg BiLSTM": "loso_", "FedWeight BiLSTM": "loso_fw_", "J1 ensemble": "loso_enst_"}
CONF = {"FedAvg BiLSTM": "", "FedWeight BiLSTM": "_loso_fw", "J1 ensemble": "_loso_enst"}


def folder(prefix: str, seed: int, site: str) -> Path:
    return E / (f"{prefix}{site}" if seed == 0 else f"{prefix}s{seed}_{site}")


def ci(v) -> float:
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def main() -> None:
    rows = []
    for model, pre in MODELS.items():
        for seed in (0, 1, 2):
            for site in SITES:
                s = pd.read_parquet(folder(pre, seed, site) / "scores_cal_test.parquet")
                q = s[(s.site == site) & (s.split == "test")]
                q = q[restrict_hours(q, 72)]
                rows.append({"model": model, "seed": seed, "new_site": site,
                             "auroc": roc_auc_score(q.target, q.score),
                             "auprc": average_precision_score(q.target, q.score)})
    d = pd.DataFrame(rows)
    d.to_csv(R / "fedweight_new_site_auroc.csv", index=False)
    pd.set_option("display.width", 220)
    per_seed = d.groupby(["model", "seed"])[["auroc", "auprc"]].mean().reset_index()
    print("New-site discrimination (mean over 6 left-out sites; mean ± 95% CI over 3 seeds)")
    for m, g in per_seed.groupby("model"):
        print(f"  {m:18s} AUROC {g.auroc.mean():.3f} ± {ci(g.auroc):.3f}   AUPRC {g.auprc.mean():.4f} ± {ci(g.auprc):.4f}")
    print("\nAUROC by left-out site (mean over seeds)")
    print(d.groupby(["new_site", "model"]).auroc.mean().unstack().round(3).to_string())

    crow = []
    for model, tag in CONF.items():
        for seed in (0, 1, 2):
            t = tag if seed == 0 else f"{tag or '_loso'}_s{seed}"
            f = R / f"conformal_sites_min2{t}_seed{seed}.csv"
            x = pd.read_csv(f)
            x["k"] = x["k"].fillna(0).astype(int)
            crow.append(x.assign(model=model, seed=seed))
    c = pd.concat(crow)
    c = c[c.method.isin(["fed_naive", "fed_robust", "min_robust_k", "hier_subsample", "hier_hcp",
                         "fed_robust_l2o", "min_l2o_k"]) & c.k.isin([0, 10])]
    met = ["coverage_mean", "below_target", "worst_site_coverage", "nonseptic_alarmed", "episodes_per_patient_day"]
    s = c.groupby(["alpha", "method", "model"])[met].agg(["mean", ci])
    s.to_csv(R / "fedweight_conformal_3seeds.csv")
    m = c.groupby(["alpha", "method", "model"])[met].mean().round(3)
    print("\nNew-site conformal study (3 seeds)")
    print(m.to_string())


if __name__ == "__main__":
    main()
