"""Federated XGBoost (tree bagging), hospital-level or leave-one-site-out.

  --mode hospitals : clients = hospitals A and B (pairs with the FedAvg BiLSTM)
  --mode loso      : for each of the 6 sites, clients = the other 5 sites
                     (pairs with experiments/loso_<site> BiLSTM models)
Features: the 110 model inputs + trend features (src/data/trend.py), as scripts/train_gbm.py.
Each client trains on its pre-onset train hours: all positives + 10x sampled negatives.
Best round = example-weighted val AUPRC on the clients' hashed early-stop patients.

Usage: python scripts/train_fedxgb.py --mode hospitals
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.fast_windows import WindowStore  # noqa: E402
from src.data.sites import SITES, patient_sites  # noqa: E402
from src.data.trend import trend_features  # noqa: E402
from src.eval.metrics import restrict_hours  # noqa: E402
from src.eval.patient_burden import burden  # noqa: E402
from src.federated.fedxgb import booster, empty_model, local_round, merge  # noqa: E402

DATA = ROOT / "data" / "processed" / "cinc2019" / "windows_ready.parquet"


def train_fed(F, y, clients: dict, val: dict, args, rng) -> tuple[bytes, dict]:
    n = len(clients)
    neg_ratio = getattr(args, "neg_ratio", 10)
    params = {"objective": "binary:logistic", "eval_metric": "aucpr", "device": "cuda",
              "tree_method": "hist", "max_depth": getattr(args, "depth", 6),
              "min_child_weight": getattr(args, "mcw", 20), "lambda": getattr(args, "lam", 1.0),
              "subsample": getattr(args, "subsample", 0.8),
              "colsample_bytree": getattr(args, "colsample", 0.8), "eta": args.eta / n,
              "base_score": 1 / (neg_ratio + 1), "seed": args.seed, "verbosity": 0}
    dtr = {}
    for c, rows in clients.items():
        pos, neg = rows[y[rows] == 1], rows[y[rows] == 0]
        r = np.concatenate([pos, rng.choice(neg, min(len(neg), neg_ratio * len(pos)), replace=False)])
        dtr[c] = xgb.DMatrix(F[r], label=y[r])
    dval = {c: xgb.DMatrix(F[v]) for c, v in val.items()}
    g = empty_model(params, next(iter(dtr.values())))
    best, best_raw, hist, best_rnd = -1.0, None, {}, 0
    for rnd in range(1, args.rounds + 1):
        g = merge(g, [local_round(g, d, params, args.k) for d in dtr.values()])
        bst = booster(g, params)
        aps = [average_precision_score(y[val[c]], bst.predict(dval[c])) for c in val]
        v = float(np.average(aps, weights=[len(val[c]) for c in val]))
        hist[rnd] = v
        if v > best:
            best, best_raw, best_rnd = v, g, rnd
        elif rnd - best_rnd >= args.patience:
            break
    print(f"  best round {best_rnd} (val AUPRC {best:.4f}), stopped at {rnd}", flush=True)
    return best_raw, {"params": params, "best_round": best_rnd, "val_auprc": hist}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="hospitals", choices=["hospitals", "loso"])
    ap.add_argument("--sites", nargs="+", default=SITES)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--k", type=int, default=10, help="trees per client per round")
    ap.add_argument("--eta", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--mcw", type=float, default=20)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample", type=float, default=0.8)
    ap.add_argument("--neg-ratio", type=int, default=10)
    ap.add_argument("--tag", default="", help="suffix for output folders, e.g. _t")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    store = WindowStore(DATA, drop_features=["ICULOS"])
    meta = store.meta
    F = np.concatenate([store.X.numpy(), trend_features(store)], 1)
    store.X = None
    y = meta["target"].to_numpy()
    site = meta["patient_id"].map(patient_sites()).to_numpy()
    tr = ((meta["split"] == "train") & (meta["pre_onset"] == 1)).to_numpy()
    es = meta["patient_id"].map(lambda p: zlib.crc32(p.encode()) % 10 == 0).to_numpy()
    ev = np.flatnonzero(meta["split"].isin(["cal", "test"]).to_numpy())
    dev = xgb.DMatrix(F[ev])
    print(f"features {F.shape} in {time.time() - t0:.0f}s", flush=True)

    if args.mode == "hospitals":
        nm = f"fedxgb{args.tag}" + ("" if args.seed == 0 else f"_s{args.seed}")
        jobs = {nm: {h: meta["hospital"].to_numpy() == h for h in ("A", "B")}}
    else:
        pre = f"loso_xgb{args.tag}_" if args.seed == 0 else f"loso_xgb{args.tag}_s{args.seed}_"
        jobs = {f"{pre}{s}": {x: site == x for x in SITES if x != s} for s in args.sites}

    for name, groups in jobs.items():
        t = time.time()
        out = ROOT / "experiments" / name
        out.mkdir(parents=True, exist_ok=True)
        clients = {c: np.flatnonzero(m & tr & ~es) for c, m in groups.items()}
        val = {c: np.flatnonzero(m & tr & es) for c, m in groups.items()}
        print(f"[{name}] clients {list(clients)}", flush=True)
        raw, info = train_fed(F, y, clients, val, args, rng)
        (out / "model.json").write_bytes(raw)
        sc = meta.iloc[ev].reset_index(drop=True).assign(
            score=booster(raw, info["params"]).predict(dev), site=site[ev])
        sc.to_parquet(out / "scores_cal_test.parquet", index=False)
        json.dump({"args": vars(args), **info}, open(out / "run.json", "w"), indent=1)
        if args.mode == "hospitals":
            res = []
            for h in ("A", "B"):
                q = sc[(sc.hospital == h) & (sc.split == "test")]
                q = q[restrict_hours(q, 72)]
                res.append({"test_hospital": h, "auroc": roc_auc_score(q.target, q.score),
                            "auprc": average_precision_score(q.target, q.score)})
            pd.DataFrame(res).to_csv(out / "results_72h.csv", index=False)
            b = burden(sc)
            b.to_csv(out / "patient_burden.csv", index=False)
            print(pd.DataFrame(res).round(4).to_string(index=False))
            print(b.round(3).to_string(index=False))
        print(f"[{name}] {(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
