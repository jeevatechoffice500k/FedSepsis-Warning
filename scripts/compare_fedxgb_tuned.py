"""Current vs tuned federated XGBoost (hospital clients), mean ± SD over seeds 0-2."""
import pandas as pd

rows, bur = [], []
for tag, name in [("", "current"), ("_t", "tuned")]:
    for s, suf in [(0, ""), (1, "_s1"), (2, "_s2")]:
        d = f"experiments/fedxgb{tag}{suf}"
        rows.append(pd.read_csv(d + "/results_72h.csv").assign(model=name, seed=s))
        bur.append(pd.read_csv(d + "/patient_burden.csv").assign(model=name, seed=s))
r, b = pd.concat(rows), pd.concat(bur)
print(r.groupby(["model", "test_hospital"])[["auroc", "auprc"]].agg(["mean", "std"]).round(4))
print(b.columns.tolist())
keys = ["model"] + [c for c in ("hospital", "sensitivity_target") if c in b.columns]
pd.set_option("display.width", 250)
print(b.groupby(keys).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
