"""Gradient-boosting reference model (centralized) to measure how much separation the
features allow. GBMs on hand-made trend features were the strongest CinC 2019 entries.

Features per hour: the 110 model inputs (values, missing masks, time since measured,
demographics) + for 16 key variables the 6 h and 24 h means and the change over 6 h,
all from past and present hours of the same stay only.
Training: pre-onset hours of train patients, all positives + 10x sampled negatives;
early stopping on the same 10% hashed train patients as the BiLSTM runs.

Usage: python scripts/train_gbm.py [--name gbm]
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.fast_windows import WindowStore  # noqa: E402
from src.data.trend import KEY, trend_features  # noqa: E402
from src.eval.metrics import restrict_hours  # noqa: E402
from src.eval.patient_burden import burden  # noqa: E402

DATA = ROOT / "data" / "processed" / "cinc2019" / "windows_ready.parquet"
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gbm")
    ap.add_argument("--neg_ratio", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = ROOT / "experiments" / args.name
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    store = WindowStore(DATA, drop_features=["ICULOS"])
    meta = store.meta
    F = np.concatenate([store.X.numpy(), trend_features(store)], 1)
    store.X = None                      # free ~0.7 GB; only F is used from here
    names = store.feature_cols + [f"{k}_{s}" for k in KEY for s in ("mean6", "mean24", "diff6")]
    print(f"features {F.shape} in {time.time() - t0:.0f}s", flush=True)

    y = meta["target"].to_numpy()
    in_train = (meta["split"] == "train") & (meta["pre_onset"] == 1)
    es = meta["patient_id"].map(lambda p: zlib.crc32(p.encode()) % 10 == 0)
    tr, va = np.flatnonzero(in_train & ~es), np.flatnonzero(in_train & es)
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    rows = np.concatenate([pos, rng.choice(neg, int(args.neg_ratio * len(pos)), replace=False)])
    # Validation for early stopping: a sample of the hashed val patients' hours.
    clf = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=100, l2_regularization=1.0,
                                         early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=30, random_state=args.seed)
    clf.fit(F[rows], y[rows])
    sv = clf.predict_proba(F[va])[:, 1]
    print(f"fit {clf.n_iter_} iters in {time.time() - t0:.0f}s | val AUPRC {average_precision_score(y[va], sv):.4f} "
          f"AUROC {roc_auc_score(y[va], sv):.4f}", flush=True)

    ev = np.flatnonzero(meta["split"].isin(["cal", "test"]).to_numpy())
    sc = meta.iloc[ev].reset_index(drop=True).assign(score=clf.predict_proba(F[ev])[:, 1])
    sc.to_parquet(out / "scores_cal_test.parquet", index=False)
    res = []
    for h in ("A", "B"):
        t = sc[(sc.hospital == h) & (sc.split == "test")]
        t = t[restrict_hours(t, 72)]
        res.append({"test_hospital": h, "auroc": roc_auc_score(t.target, t.score),
                    "auprc": average_precision_score(t.target, t.score)})
    res = pd.DataFrame(res)
    res.to_csv(out / "results_72h.csv", index=False)
    b = burden(sc)
    b.to_csv(out / "patient_burden.csv", index=False)
    json.dump({"args": vars(args), "n_iter": int(clf.n_iter_), "features": names}, open(out / "run.json", "w"), indent=1)
    print(res.round(4).to_string(index=False))
    print(b.round(3).to_string(index=False))
    print(f"total {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
