"""Random search for federated XGBoost (hospital clients A, B), selected on federated validation.

Selection metric = the clients' example-weighted val AUPRC on hashed early-stop patients
(the same signal train_fedxgb.py uses for its best round). Cal/test hours are never used
for selection; test AUROC is recorded only for the report.
Writes results/fedxgb_tuning.csv (one row per config, appended as it goes).

Usage: python scripts/tune_fedxgb.py --n 48 --deadline 07:30
"""
import argparse
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.data.fast_windows import WindowStore  # noqa: E402
from src.data.trend import trend_features  # noqa: E402
from src.eval.metrics import restrict_hours  # noqa: E402
from src.federated.fedxgb import booster  # noqa: E402
from train_fedxgb import DATA, train_fed  # noqa: E402

SPACE = {"depth": [3, 4, 6, 8], "mcw": [5, 20, 50, 100], "lam": [1.0, 5.0, 20.0],
         "subsample": [0.6, 0.8, 1.0], "colsample": [0.4, 0.6, 0.8],
         "eta": [0.05, 0.1, 0.2], "k": [5, 10, 20], "neg_ratio": [5, 10, 30]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--deadline", default="07:30", help="no new config starts after HH:MM")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    hh, mm = map(int, a.deadline.split(":"))
    rng = np.random.default_rng(1234)
    out = ROOT / "results" / "fedxgb_tuning.csv"

    store = WindowStore(DATA, drop_features=["ICULOS"])
    meta = store.meta
    F = np.concatenate([store.X.numpy(), trend_features(store)], 1)
    store.X = None
    y = meta["target"].to_numpy()
    hosp = meta["hospital"].to_numpy()
    tr = ((meta["split"] == "train") & (meta["pre_onset"] == 1)).to_numpy()
    es = meta["patient_id"].map(lambda p: zlib.crc32(p.encode()) % 10 == 0).to_numpy()
    clients = {h: np.flatnonzero((hosp == h) & tr & ~es) for h in ("A", "B")}
    val = {h: np.flatnonzero((hosp == h) & tr & es) for h in ("A", "B")}
    te = meta[meta["split"] == "test"]
    te = te[restrict_hours(te, 72)]
    dte = xgb.DMatrix(F[te.index.to_numpy()])

    base = dict(depth=6, mcw=20, lam=1.0, subsample=0.8, colsample=0.8, eta=0.1, k=10, neg_ratio=10)
    cfgs = [base] + [{p: v[rng.integers(len(v))] for p, v in SPACE.items()} for _ in range(a.n - 1)]
    for i, c in enumerate(cfgs):
        now = datetime.now()
        if (now.hour, now.minute) >= (hh, mm) and now.hour < 12:
            print(f"deadline reached at {now:%H:%M}, stopping", flush=True)
            break
        t = time.time()
        args = SimpleNamespace(rounds=80, patience=10, seed=a.seed, **c)
        raw, info = train_fed(F, y, clients, val, args, np.random.default_rng(a.seed))
        s = booster(raw, info["params"]).predict(dte)
        rec = {"cfg": i, **c, "best_round": info["best_round"],
               "val_auprc": max(info["val_auprc"].values()), "minutes": (time.time() - t) / 60}
        for h in ("A", "B"):
            m = (te.hospital == h).to_numpy()
            rec[f"test_auroc_{h}"] = roc_auc_score(te.target.to_numpy()[m], s[m])
        pd.DataFrame([rec]).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"{now:%H:%M} cfg {i}: {c} -> val {rec['val_auprc']:.4f} "
              f"A {rec['test_auroc_A']:.3f} B {rec['test_auroc_B']:.3f} ({rec['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
