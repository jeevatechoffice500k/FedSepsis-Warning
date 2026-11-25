"""Tables (CSV) and figures (PNG, 300 dpi) for the J1 manuscript and supplement.

Every number in paper/ comes from saved experiment outputs; nothing is retrained.
Outputs: paper/tables/*.csv, paper/figures/*.png
Usage: python scripts/make_paper_assets.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.sites import SITES  # noqa: E402
from src.eval.metrics import restrict_hours  # noqa: E402
from src.eval.patient_burden import burden  # noqa: E402

E, R = ROOT / "experiments", ROOT / "results"
OUT = ROOT / "paper"
TAB, FIG = OUT / "tables", OUT / "figures"
KEY = ["patient_id", "hour"]
SUF = ["", "_s1", "_s2"]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(E / name / "scores_cal_test.parquet").sort_values(KEY).reset_index(drop=True)


def ens(a: str, b: str) -> pd.DataFrame:
    x, y = load(a), load(b)
    assert (x[KEY].to_numpy() == y[KEY].to_numpy()).all()
    return x.assign(score=(x["score"].to_numpy() + y["score"].to_numpy()) / 2)


def hospital_metrics(sc: pd.DataFrame) -> dict:
    out = {}
    b = burden(sc, sens=(0.8,)).set_index("hospital")
    for h in ("A", "B"):
        q = sc[(sc.hospital == h) & (sc.split == "test")]
        q = q[restrict_hours(q, 72)]
        out[f"auroc_{h}"] = roc_auc_score(q.target, q.score)
        out[f"auprc_{h}"] = average_precision_score(q.target, q.score)
        out[f"nsa80_{h}"] = b.loc[h, "nonseptic_alarmed"]
    return out


def table_hospital() -> pd.DataFrame:
    dp = "dpt_eps{e}_b1024_lr3e-3_r{r}"
    models = {
        "Central (pooled)": [f"v2_base{s}" for s in SUF],
        "Local, hospital A only": [f"local_A_v2_s{i}" for i in range(3)],
        "Local, hospital B only": [f"local_B_v2_s{i}" for i in range(3)],
        "FedAvg BiLSTM": [f"fedavg{s}" for s in SUF],
        "FedProx BiLSTM (mu = 0.01)": [f"fedprox_mu0.01{s}" for s in SUF],
        "Federated XGBoost (default)": [f"fedxgb{s}" for s in SUF],
        "Federated XGBoost (tuned)": [f"fedxgb_t{s}" for s in SUF],
        "Proposed ensemble (FedAvg BiLSTM + tuned fed. XGBoost)": [("fedavg" + s, "fedxgb_t" + s) for s in SUF],
        "DP FedAvg, epsilon = 1, 12 rounds": [dp.format(e=1, r=12) + s for s in SUF],
        "DP FedAvg, epsilon = 3, 12 rounds": [dp.format(e=3, r=12) + s for s in SUF],
        "DP FedAvg, epsilon = 8, 12 rounds": [dp.format(e=8, r=12) + s for s in SUF],
        "DP FedAvg, epsilon = 8, 24 rounds": [dp.format(e=8, r=24) + s for s in SUF],
    }
    rows = []
    for m, runs in models.items():
        for seed, r in enumerate(runs):
            sc = ens(*r) if isinstance(r, tuple) else load(r)
            rows.append({"model": m, "seed": seed, **hospital_metrics(sc)})
        print("hospital table:", m, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(TAB / "hospital_level_per_seed.csv", index=False)
    s = d.groupby("model", sort=False).agg(["mean", "std"]).drop(columns="seed")
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.reset_index().to_csv(TAB / "table3_hospital_level.csv", index=False)
    return s.reset_index()


def table_conformal() -> pd.DataFrame:
    s = pd.read_csv(R / "conformal_sites_min2_3seeds.csv")
    s.to_csv(TAB / "conformal_all_models.csv", index=False)
    keep = ["fed_naive", "hier_pool", "hier_hcp", "hier_subsample", "local_k", "fed_robust",
            "fed_robust_l2o", "min_robust_k", "min_l2o_k"]
    t = s[(s.model == "BiLSTM+XGB tuned") & s.method.isin(keep) & s.k.isin([0, 10])].copy()
    t["order"] = t.method.map({m: i for i, m in enumerate(keep)})
    t = t.sort_values(["alpha", "order"], ascending=[False, True]).drop(columns="order")
    t.to_csv(TAB / "table4_conformal_ensemble.csv", index=False)
    return t


def table_by_site() -> pd.DataFrame:
    fs = {0: "conformal_sites_min2_loso_enst_by_site_seed0.csv", 1: "conformal_sites_min2_loso_enst_s1_by_site_seed1.csv",
          2: "conformal_sites_min2_loso_enst_s2_by_site_seed2.csv"}
    d = pd.concat([pd.read_csv(R / f).assign(seed=s) for s, f in fs.items()])
    d["k"] = d["k"].fillna(0).astype(int)
    g = d.groupby(["alpha", "method", "k", "new_site"])[["cov", "nsa", "episodes"]].mean().reset_index()
    g.to_csv(TAB / "supp_conformal_by_site.csv", index=False)
    return g


def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="#333333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, wrap=True)

    def arrow(x1, y1, x2, y2, text=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=0.8, color="#333333"))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, text, ha="center", fontsize=6.5, style="italic")

    ys = [46, 30, 8]
    for name, y in zip(["Source site 1", "Source site 2", "Source site m"], ys):
        box(1, y, 20, 10, f"{name}\nhourly EHR windows\n(48 h, 108 inputs)", "#E8EEF7")
        box(25, y, 18, 10, "Local training\nBiLSTM + XGBoost\n(optional DP-SGD)", "#F4F4F4")
        arrow(21, y + 5, 25, y + 5)
    ax.text(11, 22, "...", ha="center", va="center", fontsize=12)
    ax.text(34, 22, "...", ha="center", va="center", fontsize=12)
    box(56, 38, 20, 18, "Server: training\nFedAvg (BiLSTM)\ntree bagging (XGBoost)\nprobability average", "#FCEBD9")
    box(56, 4, 20, 24, "Server: calibration\n1. robust level a*\n(leave-one-site-out)\n2. lowest leave-one-\nsource-out threshold t*", "#FCEBD9")
    for y in ys:
        arrow(43, y + 6.5, 56, 47)
        arrow(43, y + 3.5, 56, 16)
    ax.text(49.5, 57.5, "model weights and trees", ha="center", fontsize=6.8, style="italic")
    ax.text(49.5, 1.0, "septic-score histograms", ha="center", fontsize=6.8, style="italic")
    box(81, 38, 18, 16, "New site, zero-shot\nalert if score >= t*", "#E3F1E3")
    box(81, 8, 18, 20, "New site, few-shot\nk labelled septic\npatients:\nt = min(t*, t_local)", "#E3F1E3")
    arrow(76, 47, 81, 47)
    arrow(76, 16, 81, 42)
    arrow(90, 38, 90, 28)
    fig.savefig(FIG / "fig1_architecture.png")
    plt.close(fig)


def fig_privacy(h: pd.DataFrame) -> None:
    dp = h[h.model.str.startswith("DP FedAvg")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    labels = ["1", "3", "8", "8 (24 rounds)"]
    fa = h[h.model == "FedAvg BiLSTM"].iloc[0]
    for ax, hosp in zip(axes, ("A", "B")):
        ax.errorbar(range(4), dp[f"auroc_{hosp}_mean"], yerr=dp[f"auroc_{hosp}_std"], fmt="o-", color="#4C72B0",
                    capsize=3, ms=4, label="DP FedAvg")
        ax.axhline(fa[f"auroc_{hosp}_mean"], color="#C44E52", ls="--", lw=1, label="FedAvg, no DP")
        ax.set_xticks(range(4), labels)
        ax.set_xlabel("privacy budget epsilon")
        ax.set_title(f"Hospital {hosp}")
        ax.set_ylim(0.55, 0.85)
    axes[0].set_ylabel("hourly AUROC (test, first 72 h)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(FIG / "fig2_privacy_utility.png")
    plt.close(fig)


NAMES = {"fed_naive": "Naive federated", "hier_pool": "CDF pooling", "hier_hcp": "HCP",
         "hier_subsample": "Repeated subsampling", "local_k": "Local only (k = 10)",
         "fed_robust": "Site-robust (pooled)", "fed_robust_l2o": "Proposed zero-shot",
         "min_robust_k": "Site-robust + local", "min_l2o_k": "Proposed few-shot (k = 10)"}


def fig_tradeoff(t: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    mk = {"fed_naive": ("s", "#7F7F7F"), "hier_pool": ("v", "#7F7F7F"), "hier_hcp": ("D", "#8172B2"),
          "hier_subsample": ("d", "#8172B2"), "local_k": ("^", "#937860"), "fed_robust_l2o": ("o", "#C44E52"),
          "min_l2o_k": ("P", "#C44E52")}
    for ax, a in zip(axes, (0.2, 0.1)):
        q = t[(t.alpha == a) & t.method.isin(mk)]
        for _, r in q.iterrows():
            m, c = mk[r.method]
            ax.errorbar(100 * r.nonseptic_alarmed, 100 * r.below_target, yerr=100 * r.below_target_ci,
                        xerr=100 * r.nonseptic_alarmed_ci, fmt=m, color=c, ms=6, capsize=2, lw=0.8,
                        label=NAMES[r.method])
        ax.axhline(100 / 6, color="k", ls=":", lw=1)
        ax.text(51, 100 / 6 + 1.5, "Theorem 1 bound, 1/(m+1)", fontsize=7)
        ax.set_title(f"Target sensitivity {1 - a:.0%}")
        ax.set_xlabel("non-septic patients alarmed (%)")
        ax.set_xlim(50, 102)
    axes[0].set_ylabel("evaluations below target (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(FIG / "fig3_tradeoff.png")
    plt.close(fig)


def fig_by_site(g: pd.DataFrame) -> None:
    meths = ["fed_naive", "hier_hcp", "fed_robust_l2o", "min_l2o_k"]
    cols = ["#7F7F7F", "#8172B2", "#C44E52", "#E8A0A2"]
    q = g[(g.alpha == 0.2) & g.method.isin(meths) & (g.k.isin([0, 10]))]
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    w = 0.2
    for i, (m, c) in enumerate(zip(meths, cols)):
        v = q[(q.method == m) & ((q.k == 10) if m == "min_l2o_k" else (q.k == 0))].set_index("new_site").reindex(SITES)
        ax.bar(np.arange(6) + (i - 1.5) * w, v["cov"], w, color=c, label=NAMES[m])
    ax.axhline(0.8, color="k", ls="--", lw=1)
    ax.set_xticks(range(6), SITES)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("sensitivity at the new site")
    ax.set_xlabel("left-out (new) site")
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.savefig(FIG / "fig4_by_site.png")
    plt.close(fig)


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if "--figs" in sys.argv and (TAB / "table3_hospital_level.csv").exists():
        h = pd.read_csv(TAB / "table3_hospital_level.csv")
    else:
        h = table_hospital()
    t = table_conformal()
    g = table_by_site()
    fig_architecture()
    fig_privacy(h)
    fig_tradeoff(t)
    fig_by_site(g)
    for src, dst in [("subgroup_conformal_coverage.png", "fig5_subgroups.png"),
                     ("shap_top_variables.png", "fig6_shap.png"),
                     ("bilstm_attr_by_lag.png", "figS1_bilstm_lag.png"),
                     ("shap_xgb_beeswarm.png", "figS2_xgb_beeswarm.png"),
                     ("subgroup_hospital.png", "figS3_subgroup_hospital.png")]:
        shutil.copy(ROOT / "figures" / src, FIG / dst)
    for f in ["fedweight_new_site_auroc.csv", "fedweight_conformal_3seeds.csv", "subgroups_conformal.csv",
              "subgroups_hospital.csv", "shap_variables.csv", "shap_types.csv", "fedxgb_tuning.csv"]:
        shutil.copy(R / f, TAB / f)
    pd.set_option("display.width", 250)
    print(h.round(3).to_string(index=False))
    print(t[["alpha", "method", "k", "coverage_mean", "below_target", "below_target_ci", "worst_site_coverage",
             "nonseptic_alarmed", "episodes_per_patient_day"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
