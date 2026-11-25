"""Additional supplement figures (diagrams and result graphs) from saved outputs; nothing is retrained.

Outputs paper/figures/figS_*.png at 300 dpi.
Usage: .venv/Scripts/python.exe scripts/make_supp_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.sites import SITES  # noqa: E402
from src.eval.metrics import restrict_hours  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
E, R, T, FIG = ROOT / "experiments", ROOT / "results", ROOT / "paper" / "tables", ROOT / "paper" / "figures"
KEY = ["patient_id", "hour"]
GREY, PURPLE, RED, PINK, BLUE, GREEN, ORANGE = "#7F7F7F", "#8172B2", "#C44E52", "#E8A0A2", "#4C72B0", "#55A868", "#DD8452"


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(E / name / "scores_cal_test.parquet").sort_values(KEY).reset_index(drop=True)


def ens(a: str, b: str) -> pd.DataFrame:
    x, y = load(a), load(b)
    assert (x[KEY].to_numpy() == y[KEY].to_numpy()).all()
    return x.assign(score=(x["score"].to_numpy() + y["score"].to_numpy()) / 2)


def box(ax, x, y, w, h, text, fc, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=fc, ec="#333333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, lw=0.9, color="#333333"))


# ---------------------------------------------------------------- diagrams
def fig_timeline() -> None:
    """Labelling and evaluation windows for one septic patient."""
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    tau = 50
    ax.set_xlim(-2, 80)
    ax.set_ylim(-0.2, 4.2)
    ax.axis("off")
    ax.annotate("", xy=(79, 0.3), xytext=(0, 0.3), arrowprops=dict(arrowstyle="-|>", lw=0.9))
    for t in (0, 24, 48, 72):
        ax.plot([t, t], [0.22, 0.38], color="k", lw=0.8)
        ax.text(t, 0.0, f"{t} h", ha="center", va="top", fontsize=8)
    ax.text(79, 0.48, "hours in ICU", ha="right", va="bottom", fontsize=8)
    ax.axvspan(72, 79, color="#EEEEEE", zorder=0)
    ax.text(75.5, 3.9, "not\nevaluated", ha="center", va="top", fontsize=7.5, color="#555555")
    ax.axvline(tau, color=RED, lw=1.2)
    ax.text(tau + 0.6, 3.95, r"sepsis onset $\tau_p$", color=RED, fontsize=8.5, va="top")
    ax.axvline(tau - 6, color="#999999", lw=0.8, ls=":")
    ax.text(tau - 6.3, 3.95, "first positive\nchallenge label", color="#555555", fontsize=7.5, va="top", ha="right")
    rows = [(3.0, tau - 6, tau, RED, r"training target $y_{p,t}=1$ (horizon $H$ = 6 h)"),
            (2.1, tau - 48, tau, PINK, r"warning window for $S_p$ (48 h before onset)"),
            (1.2, 0, tau, BLUE, r"hours evaluated ($t<72$, $t<\tau_p$)")]
    for y, a, b, c, lab in rows:
        ax.add_patch(plt.Rectangle((a, y - 0.25), b - a, 0.5, fc=c, alpha=0.55, ec="none"))
        ax.text(a + 0.5 if a > 5 else 0.5, y, lab, va="center", fontsize=8)
    ax.add_patch(plt.Rectangle((tau, 0.95), 72 - tau, 0.5, fc="none", ec="#999999", hatch="///", lw=0))
    ax.text((tau + 72) / 2, 1.2, "removed (at or after onset)", ha="center", va="center", fontsize=7.5, color="#555555",
            bbox=dict(fc="white", ec="none", pad=1))
    fig.savefig(FIG / "figS_label_timeline.png")
    plt.close(fig)


def fig_calibration_flow() -> None:
    """Site-robust calibration and the leave-one-site-out evaluation protocol."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.9, 5)
    ax.axis("off")
    # sources
    for i, nm in enumerate(["Source 1", "Source 2", "...", "Source m"]):
        if nm == "...":
            ax.text(0.85, 4.15 - i * 0.95, "...", ha="center", fontsize=11)
            continue
        box(ax, 0.1, 3.85 - i * 0.95, 1.5, 0.6, nm + "\nscore histogram", "#DCE6F2", 7.5)
        arrow(ax, 1.65, 4.15 - i * 0.95, 2.25, 2.9)
    box(ax, 2.3, 2.35, 2.3, 1.2, "Leave-one-source-out check\nfor each level a:\ndoes source i reach 1 - alpha\nwith the others' threshold?", "#FBE5D6", 7.5)
    arrow(ax, 4.65, 2.95, 5.15, 2.95)
    box(ax, 5.2, 2.5, 2.0, 0.9, "Robust level a*\n(largest level every\nsource passes)", "#FBE5D6", 7.5)
    arrow(ax, 7.25, 2.95, 7.7, 2.95)
    box(ax, 7.75, 2.5, 2.15, 0.9, "Zero-shot threshold\nu* = min over l of\nleave-l-out thresholds", "#F4CCCC", 7.5)
    box(ax, 7.75, 0.55, 2.15, 1.0, "New site\nalerts when S_p >= u_k", "#D9EAD3", 8)
    arrow(ax, 8.82, 2.45, 8.82, 1.6)
    box(ax, 4.6, 0.55, 2.4, 1.0, "First k labelled patients\nof the new site: local\nthreshold u_k^loc", "#D9EAD3", 7.5)
    arrow(ax, 7.05, 1.05, 7.7, 1.05)
    ax.text(7.38, 1.18, "min", fontsize=7.5, ha="center")
    ax.text(0.1, -0.45, "Evaluation: each of the six sites is held out in turn\n(leave-one-site-out); its patients are split 50/50\n"
            "300 times into a few-shot pool and an evaluation half.", fontsize=7.5, va="center")
    fig.savefig(FIG / "figS_calibration_flow.png")
    plt.close(fig)


# ---------------------------------------------------------------- result graphs
def fig_roc_pr() -> None:
    runs = {"Central (pooled)": "v2_base", "Local, hospital A": "local_A_v2_s0", "Local, hospital B": "local_B_v2_s0",
            "FedAvg BiLSTM": "fedavg", "Federated XGBoost (tuned)": "fedxgb_t", "Proposed ensemble": ("fedavg", "fedxgb_t")}
    cols = [GREY, GREEN, ORANGE, BLUE, PURPLE, RED]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.0))
    prev = {}
    for (name, r), c in zip(runs.items(), cols):
        sc = ens(*r) if isinstance(r, tuple) else load(r)
        for j, h in enumerate("AB"):
            q = sc[(sc.hospital == h) & (sc.split == "test")]
            q = q[restrict_hours(q, 72)]
            y, s = q.target.to_numpy(), q.score.to_numpy()
            fpr, tpr, _ = roc_curve(y, s)
            pr, rc, _ = precision_recall_curve(y, s)
            ls = "-" if name.startswith(("Proposed", "Central")) else "--"
            axes[0, j].plot(fpr, tpr, color=c, lw=1.1, ls=ls, label=f"{name} ({roc_auc_score(y, s):.3f})")
            axes[1, j].plot(rc, pr, color=c, lw=1.0, ls=ls, label=name)
            prev[h] = y.mean()
        del sc
        print("roc:", name, flush=True)
    for j, h in enumerate("AB"):
        axes[0, j].plot([0, 1], [0, 1], color="#BBBBBB", lw=0.7)
        axes[0, j].set(title=f"Hospital {h}", xlabel="false positive rate (hourly)", ylabel="true positive rate")
        axes[0, j].legend(fontsize=6.5, frameon=False, loc="lower right", title="AUROC", title_fontsize=6.5)
        axes[1, j].axhline(prev[h], color="#BBBBBB", lw=0.7)
        axes[1, j].set(xlabel="recall", ylabel="precision", ylim=(0, 0.25))
    axes[1, 0].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "figS_roc_pr.png")
    plt.close(fig)


def fig_auroc_by_stay() -> None:
    runs = {"Central (pooled)": "v2_base", "FedAvg BiLSTM": "fedavg", "Proposed ensemble": ("fedavg", "fedxgb_t")}
    bins, labs = [0, 24, 48, 72, 10_000], ["0-23 h", "24-47 h", "48-71 h", "72 h and later"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    w = 0.26
    for i, ((name, r), c) in enumerate(zip(runs.items(), [GREY, BLUE, RED])):
        sc = ens(*r) if isinstance(r, tuple) else load(r)
        sc = sc[(sc.split == "test") & restrict_hours(sc, None)]  # all pre-onset hours, full stay
        for j, h in enumerate("AB"):
            q = sc[sc.hospital == h]
            b = pd.cut(q.hour, bins, right=False, labels=labs)
            v = [roc_auc_score(g.target, g.score) if g.target.nunique() == 2 else np.nan for _, g in q.groupby(b, observed=False)]
            axes[j].bar(np.arange(4) + (i - 1) * w, v, w, color=c, label=name)
        del sc
    for j, h in enumerate("AB"):
        axes[j].set_xticks(range(4), labs, fontsize=8)
        axes[j].set_title(f"Hospital {h}")
        axes[j].set_ylim(0.4, 0.9)
        axes[j].axhline(0.5, color="#BBBBBB", lw=0.7)
    axes[0].set_ylabel("hourly AUROC")
    axes[0].legend(fontsize=7.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(1.05, 1.22))
    fig.savefig(FIG / "figS_auroc_by_stay.png")
    plt.close(fig)


def fig_fewshot() -> None:
    s = pd.read_csv(R / "conformal_sites_min2_3seeds.csv")
    s["k"] = s["k"].fillna(0).astype(int)
    s = s[s.model == "BiLSTM+XGB tuned"]
    meth = {"local_k": ("Local only", GREEN), "min_naive_k": ("Naive federated + local", GREY),
            "min_l2o_k": ("Proposed few-shot", RED)}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for j, a in enumerate((0.2, 0.1)):
        ax = axes[j]
        for m, (lab, c) in meth.items():
            x = s[(s.alpha == a) & (s.method == m)].sort_values("k")
            z = s[(s.alpha == a) & (s.method == ("fed_robust_l2o" if m == "min_l2o_k" else "fed_naive"))]
            ks = ([0] if m != "local_k" else []) + x.k.tolist()
            bt = ([z.below_target.iloc[0]] if m != "local_k" else []) + x.below_target.tolist()
            ax.plot(ks, 100 * np.array(bt), "o-", color=c, label=lab, lw=1.2, ms=4)
        ax.axhline(100 / 6, color="k", ls=":", lw=0.9)
        ax.text(20, 100 / 6 + 1.5, "Theorem 1 bound", fontsize=7.5, ha="right")
        ax.set(title=f"{100 * (1 - a):.0f}% target", xlabel="labelled septic patients at the new site (k)",
               xticks=[0, 10, 20], ylim=(0, 60))
    axes[0].set_ylabel("new site below target (%)")
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "figS_fewshot.png")
    plt.close(fig)


def fig_site_alarm() -> None:
    g = pd.read_csv(T / "supp_conformal_by_site.csv")
    meths = [("fed_naive", 0, "Naive federated", GREY), ("hier_hcp", 0, "HCP", PURPLE),
             ("fed_robust_l2o", 0, "Proposed zero-shot", RED), ("min_l2o_k", 10, "Proposed few-shot (k = 10)", PINK)]
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    w = 0.2
    for i, (m, k, lab, c) in enumerate(meths):
        v = g[(g.alpha == 0.2) & (g.method == m) & (g.k == k)].set_index("new_site").reindex(SITES)
        ax.bar(np.arange(6) + (i - 1.5) * w, 100 * v["nsa"], w, color=c, label=lab)
    ax.set_xticks(range(6), SITES)
    ax.set(ylabel="non-septic patients alerted (%)", xlabel="left-out (new) site", ylim=(0, 100))
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.17))
    fig.savefig(FIG / "figS_site_alarm.png")
    plt.close(fig)


def fig_tuning() -> None:
    tu = pd.read_csv(R / "fedxgb_tuning.csv")
    best = tu.val_auprc.idxmax()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharex=True)
    for j, h in enumerate("AB"):
        ax = axes[j]
        ax.scatter(tu.val_auprc, tu[f"test_auroc_{h}"], s=12, color=BLUE, alpha=0.7, lw=0)
        ax.scatter(tu.val_auprc[best], tu[f"test_auroc_{h}"][best], s=40, color=RED, marker="*", label="selected")
        r = tu[["val_auprc", f"test_auroc_{h}"]].corr().iloc[0, 1]
        ax.set(title=f"Hospital {h} (r = {r:.2f})", xlabel="federated validation AUPRC")
    axes[0].set_ylabel("test AUROC (first 72 h)")
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "figS_tuning.png")
    plt.close(fig)


def fig_fedweight() -> None:
    fw = pd.read_csv(R / "fedweight_new_site_auroc.csv")
    g = fw.groupby(["new_site", "model"]).auroc.agg(["mean", "std"]).reset_index()
    models = [("FedAvg BiLSTM", BLUE), ("FedWeight BiLSTM", ORANGE), ("J1 ensemble", RED)]
    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    w = 0.26
    for i, (m, c) in enumerate(models):
        v = g[g.model == m].set_index("new_site").reindex(SITES)
        ax.bar(np.arange(6) + (i - 1) * w, v["mean"], w, yerr=v["std"], color=c, capsize=2, error_kw=dict(lw=0.7),
               label="Proposed ensemble" if m == "J1 ensemble" else m)
    ax.set_xticks(range(6), SITES)
    ax.set(ylabel="hourly AUROC at the new site", xlabel="left-out (new) site", ylim=(0.5, 0.9))
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.savefig(FIG / "figS_fedweight_sites.png")
    plt.close(fig)


def fig_simulation() -> None:
    sim = pd.read_csv(R / "site_guarantee_sim.csv")
    meth = [("fail_naive", "Naive federated", GREY, "s--"), ("fail_robust", "Site-robust (pooled)", ORANGE, "^-"),
            ("fail_l2o", "Proposed zero-shot", RED, "o-"), ("fail_hcp", "HCP", PURPLE, "d-")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for j, a in enumerate((0.2, 0.1)):
        x = sim[sim.alpha == a].sort_values("m")
        ax = axes[j]
        mm = np.linspace(x.m.min(), x.m.max(), 100)
        ax.plot(mm, 100 / (mm + 1), color="k", ls=":", lw=1, label="bound 1/(m+1)")
        for col, lab, c, st in meth:
            ax.plot(x.m, 100 * x[col], st, color=c, label=lab, lw=1.1, ms=4)
        ax.set(title=f"{100 * (1 - a):.0f}% target", xlabel="number of source sites m", xticks=sorted(x.m.unique()))
    axes[0].set_ylabel("new sites below target (%)")
    fig.tight_layout()
    axes[0].legend(fontsize=7.5, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(1.05, 1.25))
    fig.savefig(FIG / "figS_simulation.png")
    plt.close(fig)


def main() -> None:
    fig_timeline()
    fig_calibration_flow()
    fig_fewshot()
    fig_site_alarm()
    fig_tuning()
    fig_fedweight()
    fig_simulation()
    print("light figures done", flush=True)
    if "--light" not in sys.argv:
        fig_roc_pr()
        fig_auroc_by_stay()
    print("done")


if __name__ == "__main__":
    main()
