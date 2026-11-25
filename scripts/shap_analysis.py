"""Explainability for the J1 ensemble (FedAvg BiLSTM + tuned federated XGBoost), CPU only.

Sample: test-split pre-onset hours in the first 72 h of stay; up to --n-pos positive hours
(target = sepsis within 6 h) and the same number of negative hours, fixed seed.
  XGBoost : exact TreeSHAP (xgboost pred_contribs) on the model's 108 inputs + 48 trend
            features; log-odds scale.
  BiLSTM  : Integrated Gradients (captum) on the 48 h x 108 input window, zero baseline
            (= train mean of every normalised input / no measurement); logit scale.
            Summed over hours -> per-input attribution; |attribution| per lag -> time profile.
Inputs are grouped into clinical variables (value + measured flag + time-since + trends)
and into input types. Importance = mean |attribution|, normalised to sum 1 per model, so
the two models can be compared. Runs for seeds 0-2 (federated models fedavg[_s*] and
fedxgb_t[_s*]) to show the ranking is stable.

Outputs: results/shap_inputs.csv, results/shap_variables.csv, results/shap_types.csv,
         results/bilstm_attr_by_lag.csv, figures/shap_*.png
Usage: python scripts/shap_analysis.py [--n-pos 1000]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.fast_windows import WindowStore  # noqa: E402
from src.data.trend import KEY, trend_features  # noqa: E402
from src.eval.metrics import restrict_hours  # noqa: E402
from src.models.bilstm import BiLSTM  # noqa: E402

DATA = ROOT / "data" / "processed" / "cinc2019" / "windows_ready.parquet"
E, R, FIG = ROOT / "experiments", ROOT / "results", ROOT / "figures"
STATIC = {"Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "Unit_unknown"}
SEEDS = [(0, ""), (1, "_s1"), (2, "_s2")]


def variable(name: str) -> str:
    for suf in ("_mean6", "_mean24", "_diff6", "_m", "_dt"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return "Unit" if name.startswith("Unit") else name


def input_type(name: str) -> str:
    if name in STATIC:
        return "demographic/admission"
    if name.endswith(("_mean6", "_mean24", "_diff6")):
        return "trend"
    if name.endswith("_m"):
        return "measured flag"
    if name.endswith("_dt"):
        return "time since measured"
    return "value"


def xgb_shap(raw_path: Path, F: np.ndarray) -> np.ndarray:
    b = xgb.Booster({"device": "cpu", "nthread": 4})
    b.load_model(str(raw_path))
    return b.predict(xgb.DMatrix(F), pred_contribs=True)[:, :-1]        # drop bias column


def bilstm_ig(pt: Path, store: WindowStore, rows: np.ndarray, n_steps: int, bs: int):
    from captum.attr import IntegratedGradients
    torch.set_num_threads(4)
    m = BiLSTM(store.n_features, hidden=64)
    m.load_state_dict(torch.load(pt, map_location="cpu"))
    m.eval()
    tot, lag = [], np.zeros(48)
    ig = IntegratedGradients(m)
    for i in range(0, len(rows), bs):
        x, valid, _ = store.batch(rows[i:i + bs])
        a = ig.attribute(x, baselines=torch.zeros_like(x), additional_forward_args=(valid,),
                         n_steps=n_steps, internal_batch_size=bs * 8).detach().numpy()
        tot.append(a.sum(1))                                              # (B, features)
        lag += np.abs(a).sum(2).sum(0)                                    # lag 47..0 -> hour order
    return np.concatenate(tot), lag[::-1] / len(rows)                     # lag[0] = prediction hour


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pos", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True)

    store = WindowStore(DATA, splits="test", drop_features=["ICULOS"])
    meta = store.meta
    T = trend_features(store)
    F = np.concatenate([store.X.numpy(), T], 1)
    names_x = list(store.feature_cols)
    names_f = names_x + [f"{k}_{s}" for k in KEY for s in ("mean6", "mean24", "diff6")]
    ok = (meta["pre_onset"] == 1).to_numpy() & restrict_hours(meta, 72).to_numpy()
    rng = np.random.default_rng(0)
    pos = np.flatnonzero(ok & (meta["target"] == 1).to_numpy())
    neg = np.flatnonzero(ok & (meta["target"] == 0).to_numpy())
    n = min(a.n_pos, len(pos))
    rows = np.sort(np.concatenate([rng.choice(pos, n, replace=False), rng.choice(neg, n, replace=False)]))
    print(f"sample: {n} positive + {n} negative test hours", flush=True)

    recs, lags, beeswarm = [], [], None
    for seed, suf in SEEDS:
        sx = xgb_shap(E / f"fedxgb_t{suf}" / "model.json", F[rows])
        if seed == 0:
            beeswarm = sx
        recs.append(pd.DataFrame({"model": "XGBoost", "seed": seed, "input": names_f,
                                  "mean_abs": np.abs(sx).mean(0)}))
        print(f"seed {seed}: XGBoost TreeSHAP done", flush=True)
        sb, lag = bilstm_ig(E / f"fedavg{suf}" / "model.pt", store, rows, a.steps, a.bs)
        recs.append(pd.DataFrame({"model": "BiLSTM", "seed": seed, "input": names_x,
                                  "mean_abs": np.abs(sb).mean(0)}))
        lags.append(pd.DataFrame({"seed": seed, "hours_before_prediction": np.arange(48),
                                  "mean_abs_attr": lag}))
        print(f"seed {seed}: BiLSTM integrated gradients done", flush=True)

    d = pd.concat(recs)
    d["share"] = d["mean_abs"] / d.groupby(["model", "seed"])["mean_abs"].transform("sum")
    d["variable"], d["type"] = d["input"].map(variable), d["input"].map(input_type)
    d.to_csv(R / "shap_inputs.csv", index=False)
    v = d.groupby(["model", "seed", "variable"])["share"].sum().reset_index()
    v["rank"] = v.groupby(["model", "seed"])["share"].rank(ascending=False)
    v.to_csv(R / "shap_variables.csv", index=False)
    t = d.groupby(["model", "seed", "type"])["share"].sum().reset_index()
    t.to_csv(R / "shap_types.csv", index=False)
    lg = pd.concat(lags)
    lg.to_csv(R / "bilstm_attr_by_lag.csv", index=False)

    # stability and agreement
    vm = v.groupby(["model", "variable"])["share"].agg(["mean", "std"]).reset_index()
    top = {m: vm[vm.model == m].nlargest(15, "mean") for m in ("XGBoost", "BiLSTM")}
    print("\nTop 15 clinical variables (share of |attribution|, mean ± SD over 3 seeds)")
    for m, x in top.items():
        print(f"-- {m}\n" + x.round(3).to_string(index=False))
    piv = vm.pivot(index="variable", columns="model", values="mean").dropna()
    print(f"\nSpearman rank agreement BiLSTM vs XGBoost over {len(piv)} variables: "
          f"{piv.corr(method='spearman').iloc[0, 1]:.2f}")
    for m in ("XGBoost", "BiLSTM"):
        sets = [set(v[(v.model == m) & (v.seed == s)].nsmallest(10, "rank").variable) for s, _ in SEEDS]
        print(f"{m}: top-10 variables shared by all 3 seeds: {len(set.intersection(*sets))}/10")
    print("\nShare by input type (mean over seeds)")
    print(t.groupby(["model", "type"])["share"].mean().unstack(0).round(3).to_string())
    lm = lg.groupby("hours_before_prediction")["mean_abs_attr"].mean()
    print(f"\nBiLSTM: share of |attribution| from the last 6 h: {lm[:6].sum() / lm.sum():.2f}, "
          f"last 24 h: {lm[:24].sum() / lm.sum():.2f}")

    plot(vm, t, lm, beeswarm, F[rows], names_f)


def plot(vm, t, lm, sx, Fs, names) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    order = vm.groupby("variable")["mean"].mean().nlargest(20).index[::-1]
    fig, ax = plt.subplots(figsize=(7, 7))
    y = np.arange(len(order))
    for off, m, c in ((-0.2, "XGBoost", "#4C72B0"), (0.2, "BiLSTM", "#DD8452")):
        q = vm[vm.model == m].set_index("variable").reindex(order)
        ax.barh(y + off, q["mean"], 0.4, xerr=q["std"], color=c, label=m)
    ax.set_yticks(y, order)
    ax.set_xlabel("share of mean |attribution| (3 seeds, ± SD)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "shap_top_variables.png", dpi=200)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(lm.index, lm.values / lm.sum(), color="#DD8452")
    ax.set_xlabel("hours before the prediction hour")
    ax.set_ylabel("share of |attribution|")
    ax.set_title("BiLSTM: which hours of the 48 h window matter")
    fig.tight_layout()
    fig.savefig(FIG / "bilstm_attr_by_lag.png", dpi=200)

    plt.figure()
    shap.summary_plot(sx, Fs, feature_names=names, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(FIG / "shap_xgb_beeswarm.png", dpi=200)
    print(f"figures -> {FIG}")


if __name__ == "__main__":
    main()
