"""Model-improvement runs (centralized, GPU): regularisation, training horizon, selection.

Differences from train_baseline.py (which stays as the original baseline):
  --dropout / --wd / --lr      stronger regularisation (the baseline overfits after 1-2 epochs)
  --horizon H                  train on "onset within H hours" (baseline 6). The patient-level
                               alarm metric looks 48 h back, so a longer horizon may fit it better.
                               Hourly AUROC/AUPRC in the report are always on the 6 h target.
  --select auprc|burden        early-stop on val AUPRC (6 h) or on patient-level burden:
                               share of non-septic val patients alarmed at 80% patient sensitivity.
Also writes patient_burden.csv (cal+test, per hospital, oracle threshold) for comparison.

Usage: python scripts/train_central_v2.py --name v2_reg --dropout 0.5 --wd 1e-3 --lr 3e-4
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
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.fast_windows import WindowStore  # noqa: E402
from src.data.trend import add_trend_features  # noqa: E402
from src.eval.patient_burden import burden, burden_score  # noqa: E402
from src.eval.report import predict, report  # noqa: E402
from src.models.bilstm import BiLSTM  # noqa: E402

DATA = ROOT / "data" / "processed" / "cinc2019" / "windows_ready.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", nargs="+", default=["A", "B"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--neg_ratio", type=float, default=10.0)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--select", default="auprc", choices=["auprc", "burden"])
    ap.add_argument("--trend", action="store_true", help="add 6/24 h means and 6 h changes of 16 key variables")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)
    out = ROOT / "experiments" / args.name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    store = WindowStore(DATA, drop_features=["ICULOS"])
    if args.trend:
        add_trend_features(store)
    meta = store.meta
    y6 = store.y.clone()
    if args.horizon != 6:
        h = meta["hours_to_onset"].to_numpy()
        store.y = torch.from_numpy(((h > 0) & (h <= args.horizon)).astype(np.float32))

    in_train = meta["hospital"].isin(args.train) & (meta["split"] == "train") & (meta["pre_onset"] == 1)
    es = meta["patient_id"].map(lambda p: zlib.crc32(p.encode()) % 10 == 0)
    tr = store.rows(in_train & ~es)
    va = store.rows(in_train & es)
    pos, neg = tr[store.y[tr].numpy() == 1], tr[store.y[tr].numpy() == 0]
    print(f"{len(tr):,} train rows ({len(pos):,} positive at {args.horizon} h), {len(va):,} val rows, "
          f"device {dev}, loaded in {time.time() - t0:.0f}s", flush=True)
    va_meta = meta.iloc[va].reset_index(drop=True)

    model = BiLSTM(store.n_features, hidden=args.hidden, dropout=args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    lossf = torch.nn.BCEWithLogitsLoss()
    best, best_ep, hist = None, -1, []
    for ep in range(args.epochs):
        model.train()
        rows = np.concatenate([pos, rng.choice(neg, min(len(neg), int(args.neg_ratio * len(pos))), replace=False)])
        rng.shuffle(rows)
        t, tot, nb = time.time(), 0.0, 0
        for b in range(0, len(rows), args.batch):
            x, v, y = (z.to(dev) for z in store.batch(rows[b:b + args.batch]))
            loss = lossf(model(x, v), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        s = predict(model, store, va)
        yv = y6[va].numpy()
        rec = {"epoch": ep, "loss": tot / nb, "val_auprc": average_precision_score(yv, s),
               "val_auroc": roc_auc_score(yv, s),
               "val_burden80": burden_score(va_meta.assign(score=s)), "sec": time.time() - t}
        hist.append(rec)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
        crit = rec["val_auprc"] if args.select == "auprc" else -rec["val_burden80"]
        if best is None or crit > best:
            best, best_ep = crit, ep
            torch.save(model.state_dict(), out / "model.pt")
        elif ep - best_ep >= args.patience:
            print("early stop", flush=True)
            break

    model.load_state_dict(torch.load(out / "model.pt"))
    store.y = y6                                          # report on the standard 6 h target
    res = report(model, store, out, args.name, "+".join(args.train))
    sc = pd.read_parquet(out / "scores_cal_test.parquet")
    b = burden(sc)
    b.to_csv(out / "patient_burden.csv", index=False)
    json.dump({"args": vars(args), "history": hist, "best_epoch": best_ep}, open(out / "run.json", "w"), indent=1)
    r = res[(res.alert_rate == 0.05) & (res.eval_window == "first 72h")]
    print(r[["test_hospital", "auroc", "auprc", "patient_sensitivity", "alarms_per_patient_day"]].to_string(index=False))
    print(b.round(3).to_string(index=False))
    print(f"total {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
