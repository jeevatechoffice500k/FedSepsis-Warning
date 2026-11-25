"""New-site conformal study over 6 sites (hospital x ICU unit), leave-one-site-out.

For each left-out site N, the model is loso_<N> (trained on the 5 other sites only).
Each repeat redraws a random 50/50 cal/test patient split at every site. Methods:
  fed_naive        pooled source histograms at level alpha (no labels from N)
  fed_robust       site-robust level from the sources (proposed, no labels from N)
  local_k          N's own conformal threshold from k labelled septic patients
  min_naive_k      lower of fed_naive and local_k
  min_robust_k     lower of fed_robust and local_k (proposed, few labels)
  fed_robust_l2o   provable variant: robust level, then the lowest leave-one-source-out
                   threshold (site-level guarantee >= 1 - 1/(m+1), docs/J1_site_guarantee.md)
  min_l2o_k        lower of fed_robust_l2o and local_k
  local_full       all of N's calibration septic patients (reference)
  hier_pool / hier_hcp / hier_subsample   hierarchical-conformal baselines (sites = groups),
                   see src/conformal/hierarchical.py; min_pool_k = lower of hier_pool and local_k

Usage: python scripts/conformal_sites.py [--repeats 300] [--smooth raw|min2|min3] [--suppress 6]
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
from src.conformal.hierarchical import hcp_threshold, pooled_threshold, subsample_threshold  # noqa: E402
from src.conformal.site_robust import l2o_threshold, robust_level  # noqa: E402
from src.data.sites import SITES  # noqa: E402

PROPOSED = {"fed_robust", "min_robust_k", "fed_robust_l2o", "min_l2o_k"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=300)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.2])
    ap.add_argument("--ks", nargs="+", type=int, default=[10, 20])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smooth", default="raw", choices=["raw", "min2", "min3"])
    ap.add_argument("--suppress", type=int, default=6, help="hours of repeat-alarm suppression")
    ap.add_argument("--models", default="loso_", help="score folders experiments/<models><site> (loso_ = BiLSTM, loso_ens_ = BiLSTM+XGBoost)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tag = ("" if args.smooth == "raw" else f"_{args.smooth}") + ("" if args.models == "loso_" else f"_{args.models.strip('_')}")
    args.out = args.out or str(ROOT / "results" / f"conformal_sites{tag}_seed{args.seed}.csv")
    rng = np.random.default_rng(args.seed)
    rows = []

    for new in SITES:
        s = pd.read_parquet(ROOT / "experiments" / f"{args.models}{new}" / "scores_cal_test.parquet")
        H = {site: HospitalScores(s, site, col="site", smooth=args.smooth, suppress_h=args.suppress)
             for site in SITES}
        sources = [x for x in SITES if x != new]
        for rep in range(args.repeats):
            sp = {site: H[site].split(rng) for site in SITES}
            hists = [client_histogram(H[x].septic_scores(sp[x][0])) for x in sources]
            new_cal = H[new].septic_scores(sp[new][0])
            test = sp[new][1]
            for a in args.alphas:
                t_naive = federated_threshold(hists, a)
                a_rob = robust_level(hists, a)
                t_rob = federated_threshold(hists, a_rob)
                t_l2o = l2o_threshold(hists, a_rob)
                ths = {("fed_naive", np.nan): t_naive, ("fed_robust", np.nan): t_rob,
                       ("fed_robust_l2o", np.nan): t_l2o,
                       ("local_full", np.nan): exact_threshold(new_cal, a),
                       ("hier_pool", np.nan): pooled_threshold(hists, a),
                       ("hier_hcp", np.nan): hcp_threshold(hists, a),
                       ("hier_subsample", np.nan): subsample_threshold(hists, a, rng)}
                for k in args.ks:
                    pick = rng.choice(new_cal, size=min(k, len(new_cal)), replace=False)
                    t_k = exact_threshold(pick, a)
                    ths[("local_k", k)] = t_k
                    ths[("min_naive_k", k)] = min(t_naive, t_k)
                    ths[("min_robust_k", k)] = min(t_rob, t_k)
                    ths[("min_l2o_k", k)] = min(t_l2o, t_k)
                    ths[("min_pool_k", k)] = min(ths[("hier_pool", np.nan)], t_k)
                for (meth, k), t in ths.items():
                    ev = H[new].evaluate(t, test)
                    rows.append(dict(new_site=new, method=meth, k=k, alpha=a, rep=rep, t=t,
                                     robust_level=a_rob, **ev))
        print(f"{new}: done ({H[new].septic.sum()} septic patients with early-warning hours)", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(Path(args.out).with_suffix(".parquet"), index=False)
    keys = ["method", "k", "alpha"]
    site_mean = df.groupby(keys + ["new_site"], dropna=False).agg(
        cov=("coverage", "mean"), alarms=("alarms_per_patient_day", "mean"),
        episodes=("episodes_per_patient_day", "mean"),
        nsa=("nonseptic_alarmed", "mean"), lvl=("robust_level", "mean")).reset_index()
    per_rep = df.assign(below=df["coverage"] < 1 - df["alpha"])
    summ = per_rep.groupby(keys, dropna=False).agg(
        coverage_mean=("coverage", "mean"), below_target=("below", "mean"),
        alarms_per_patient_day=("alarms_per_patient_day", "mean"),
        episodes_per_patient_day=("episodes_per_patient_day", "mean"),
        nonseptic_alarmed=("nonseptic_alarmed", "mean")).reset_index()
    worst = site_mean.groupby(keys, dropna=False).agg(
        worst_site_coverage=("cov", "min"),
        sites_below_target=("cov", lambda c: int((c < 1 - site_mean.loc[c.index, "alpha"]).sum()))).reset_index()
    summ = summ.merge(worst, on=keys)
    summ["proposed"] = summ["method"].isin(PROPOSED)
    summ.to_csv(args.out, index=False)
    site_mean.to_csv(Path(args.out).with_name(f"conformal_sites{tag}_by_site_seed{args.seed}.csv"), index=False)
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))
    print()
    for a in args.alphas:
        piv = site_mean[site_mean.alpha == a].assign(m=lambda d: d.method + d.k.map(
            lambda k: "" if pd.isna(k) else f"_{int(k)}")).pivot(index="m", columns="new_site", values="cov")
        print(f"coverage by left-out site, target {1 - a:.0%}")
        print(piv.round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
