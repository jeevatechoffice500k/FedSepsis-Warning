"""Subgroup checks for the J1 ensemble (FedAvg BiLSTM + tuned federated XGBoost), CPU only.

Subgroups (patients.csv): sex (CinC Gender 0 = female, 1 = male), age band, ICU unit, hospital.

Part A - hospital-level model, test split, first 72 h, seeds 0-2:
  hourly AUROC per subgroup, and at ONE threshold per hospital (set so that 80% of that
  hospital's septic test patients are alerted in the 48 h before onset, 2-hour rule) the
  subgroup's patient sensitivity and share of non-septic patients alarmed.
  -> does one threshold treat subgroups differently?
Part B - new-site conformal study (LOSO ensemble loso_enst*, seeds 0-2): thresholds exactly
  as scripts/conformal_sites.py (fed_naive, fed_robust, min_robust_k10), coverage of the
  left-out site's test septic patients split by subgroup, pooled over sites and repeats.
  -> does the sensitivity guarantee hold inside each subgroup?

Outputs: results/subgroups_hospital.csv, results/subgroups_conformal.csv, figures/subgroup_*.png
Usage: python scripts/subgroup_analysis.py [--repeats 100]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.conformal.patient import HospitalScores, client_histogram, exact_threshold, federated_threshold  # noqa: E402
from src.conformal.site_robust import l2o_threshold, robust_level  # noqa: E402
from src.data.sites import SITES  # noqa: E402
from src.eval.metrics import restrict_hours  # noqa: E402

E, R, FIG = ROOT / "experiments", ROOT / "results", ROOT / "figures"
KEY = ["patient_id", "hour"]
SEEDS = [(0, ""), (1, "_s1"), (2, "_s2")]
AGE_BINS, AGE_LAB = [0, 50, 65, 80, 200], ["<50", "50-64", "65-79", "80+"]


def patient_groups() -> pd.DataFrame:
    p = pd.read_csv(ROOT / "data" / "processed" / "cinc2019" / "patients.csv")
    g = pd.DataFrame({"patient_id": p.patient_id,
                      "sex": p.gender.map({0.0: "female", 1.0: "male"}).fillna("unknown"),
                      "age": pd.cut(p.age, AGE_BINS, right=False, labels=AGE_LAB).astype(str),
                      "unit": p.unit.fillna("unknown"),
                      "hospital_grp": p.hospital})
    return g.set_index("patient_id")


DIMS = ["sex", "age", "unit", "hospital_grp"]


def ensemble(a: str, b: str) -> pd.DataFrame:
    x = pd.read_parquet(E / a / "scores_cal_test.parquet").sort_values(KEY).reset_index(drop=True)
    y = pd.read_parquet(E / b / "scores_cal_test.parquet").sort_values(KEY).reset_index(drop=True)
    assert (x[KEY].to_numpy() == y[KEY].to_numpy()).all()
    return x.assign(score=(x["score"].to_numpy() + y["score"].to_numpy()) / 2)


def part_a(G: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seed, suf in SEEDS:
        sc = ensemble(f"fedavg{suf}", f"fedxgb_t{suf}")
        sc = sc[sc.split == "test"]
        hrs = sc[restrict_hours(sc, 72)].join(G, on="patient_id")
        for h in ("A", "B"):
            H = HospitalScores(sc, h, smooth="min2")
            t = float(np.quantile(H.warn_score[H.septic], 0.2, method="lower"))
            pg = G.loc[H.patients]
            hh = hrs[hrs.hospital == h]
            for dim in DIMS:
                for lvl in sorted(pg[dim].unique()):
                    mask = (pg[dim] == lvl).to_numpy()
                    ev = H.evaluate(t, mask)
                    q = hh[hh[dim] == lvl]
                    au = roc_auc_score(q.target, q.score) if q.target.nunique() == 2 else np.nan
                    rows.append({"seed": seed, "hospital": h, "dim": dim, "group": lvl,
                                 "n_patients": int(mask.sum()), "n_septic": int((mask & H.septic).sum()),
                                 "auroc": au, "sensitivity_at_80": ev["coverage"],
                                 "nonseptic_alarmed_at_80": ev["nonseptic_alarmed"],
                                 "episodes_per_patient_day": ev["episodes_per_patient_day"]})
    return pd.DataFrame(rows)


def part_b(G: pd.DataFrame, repeats: int) -> pd.DataFrame:
    rows = []
    for seed, suf in SEEDS:
        rng = np.random.default_rng(seed)
        pre = "loso_enst_" if seed == 0 else f"loso_enst{suf}_"
        for new in SITES:
            s = pd.read_parquet(E / f"{pre}{new}" / "scores_cal_test.parquet")
            H = {x: HospitalScores(s, x, col="site", smooth="min2") for x in SITES}
            N = H[new]
            pg = G.loc[N.patients]
            masks = {(d, l): (pg[d] == l).to_numpy() for d in DIMS for l in pg[d].unique()}
            sources = [x for x in SITES if x != new]
            for _ in range(repeats):
                sp = {x: H[x].split(rng) for x in SITES}
                hists = [client_histogram(H[x].septic_scores(sp[x][0])) for x in sources]
                cal, test = N.septic_scores(sp[new][0]), sp[new][1]
                for a in (0.1, 0.2):
                    t_naive = federated_threshold(hists, a)
                    a_rob = robust_level(hists, a)
                    t_rob = federated_threshold(hists, a_rob)
                    t_l2o = l2o_threshold(hists, a_rob)
                    pick = rng.choice(cal, size=min(10, len(cal)), replace=False)
                    t_loc = exact_threshold(pick, a)
                    ths = {"fed_naive": t_naive, "fed_robust": t_rob,
                           "min_robust_k10": min(t_rob, t_loc),
                           "fed_robust_l2o": t_l2o, "min_l2o_k10": min(t_l2o, t_loc)}
                    for meth, t in ths.items():
                        hit = N.warn_score >= t
                        for (d, l), m in masks.items():
                            sep = test & N.septic & m
                            ns = test & N.nonseptic & m
                            rows.append((seed, new, a, meth, d, l, int(sep.sum()), int(hit[sep].sum()),
                                         int(ns.sum()), int((N.max_score[ns] >= t).sum())))
            print(f"seed {seed} {new} done", flush=True)
    d = pd.DataFrame(rows, columns=["seed", "new_site", "alpha", "method", "dim", "group",
                                    "n_septic", "n_alerted", "n_nonseptic", "n_nonseptic_alarmed"])
    return d.groupby(["seed", "alpha", "method", "dim", "group"])[
        ["n_septic", "n_alerted", "n_nonseptic", "n_nonseptic_alarmed"]].sum().reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=100)
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    G = patient_groups()
    pd.set_option("display.width", 220)

    A = part_a(G)
    A.to_csv(R / "subgroups_hospital.csv", index=False)
    sa = A.groupby(["hospital", "dim", "group"]).agg(
        n_patients=("n_patients", "first"), n_septic=("n_septic", "first"),
        auroc=("auroc", "mean"), auroc_sd=("auroc", "std"),
        sens80=("sensitivity_at_80", "mean"), nonseptic_alarmed=("nonseptic_alarmed_at_80", "mean"),
        episodes=("episodes_per_patient_day", "mean")).reset_index()
    print("Part A: hospital-level ensemble, one threshold per hospital at 80% patient sensitivity")
    print(sa.round(3).to_string(index=False))

    B = part_b(G, a.repeats)
    B["coverage"] = B.n_alerted / B.n_septic
    B["nonseptic_alarmed"] = B.n_nonseptic_alarmed / B.n_nonseptic
    B.to_csv(R / "subgroups_conformal.csv", index=False)
    sb = B.groupby(["alpha", "method", "dim", "group"]).agg(
        septic_per_seed=("n_septic", "mean"), coverage=("coverage", "mean"),
        coverage_sd=("coverage", "std"), nonseptic_alarmed=("nonseptic_alarmed", "mean")).reset_index()
    sb["target"] = 1 - sb["alpha"]
    sb["meets_target"] = sb["coverage"] >= sb["target"] - 1e-9
    print("\nPart B: new-site conformal coverage by subgroup (pooled over 6 left-out sites x repeats)")
    print(sb.round(3).to_string(index=False))
    plot(sa, sb)


def plot(sa: pd.DataFrame, sb: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, a in zip(axes, (0.2, 0.1)):
        q = sb[(sb.alpha == a) & (sb.dim != "hospital_grp")].copy()
        q["label"] = q.dim + ": " + q.group
        labels = list(dict.fromkeys(q.label))
        y = np.arange(len(labels))
        for off, m, c in ((-0.25, "fed_naive", "#7F7F7F"), (0, "fed_robust_l2o", "#C44E52"),
                          (0.25, "min_l2o_k10", "#E8A0A2")):
            r = q[q.method == m].set_index("label").reindex(labels)
            ax.errorbar(r.coverage, y + off, xerr=r.coverage_sd, fmt="o", color=c, label=m, ms=4)
        ax.axvline(1 - a, color="k", ls="--", lw=1)
        ax.set_yticks(y, labels)
        ax.set_title(f"target {1 - a:.0%}")
        ax.set_xlabel("septic patients alerted in time (new site)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "subgroup_conformal_coverage.png", dpi=200)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    q = sa[sa.dim != "hospital_grp"].copy()
    q["label"] = q.hospital + " " + q.dim + ": " + q.group
    for ax, col, xl in ((axes[0], "auroc", "hourly AUROC"),
                        (axes[1], "sens80", "patient sensitivity at the hospital's 80% threshold")):
        ax.barh(q.label, q[col], color="#4C72B0")
        ax.set_xlabel(xl)
        if col == "sens80":
            ax.axvline(0.8, color="k", ls="--", lw=1)
        ax.set_xlim(0.5 if col == "auroc" else 0.4, 1)
    fig.tight_layout()
    fig.savefig(FIG / "subgroup_hospital.png", dpi=200)
    print(f"figures -> {FIG}")


if __name__ == "__main__":
    main()
