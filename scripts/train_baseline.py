"""Train a centralized or local-only BiLSTM baseline (non-federated).

  centralized: --train A B     local-only: --train A   or   --train B

Training uses pre-onset hours of the chosen hospitals' train split, with every positive
hour and a fresh random sample of negatives each epoch. 10% of train patients are held
out for early stopping. The calibration split is never trained on: its scores are used
(without labels) to set each hospital's alarm threshold at a fixed alert rate, and are
saved for conformal calibration later.

Usage:  python scripts/train_baseline.py --train A B --name central --threads 6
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.fast_windows import WindowStore  # noqa: E402
from src.eval.metrics import (alarm_rate_by_stay_hour, evaluate, restrict_hours,  # noqa: E402
                              threshold_for_alert_rate)
from src.models.bilstm import BiLSTM  # noqa: E402

DATA = ROOT / "data" / "processed" / "cinc2019" / "windows_ready.parquet"


@torch.no_grad()
def predict(model, store, rows, bs=4096):
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        x, v, _ = store.batch(rows[i:i + bs])
        out.append(torch.sigmoid(model(x, v)))
    return torch.cat(out).numpy() if out else np.array([])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, help="hospitals to train on, e.g. A B")
    ap.add_argument("--name", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--neg_ratio", type=float, default=10.0, help="negatives per positive per epoch")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--alert_rates", nargs="+", type=float, default=[0.02, 0.05, 0.10])
    ap.add_argument("--drop", nargs="*", default=["ICULOS"],
                    help="features withheld from the model (ICULOS = stay-length shortcut)")
    ap.add_argument("--eval_hours", nargs="+", type=int, default=[72, 0],
                    help="evaluate within the first N stay hours; 0 = whole stay")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_batches", type=int, default=0, help="limit batches/epoch (timing runs)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = ROOT / "experiments" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    store = WindowStore(DATA, drop_features=args.drop)
    meta = store.meta
    print(f"Loaded {len(meta):,} patient-hours, {store.n_features} features "
          f"(dropped: {args.drop or 'none'}) in {time.time() - t0:.0f}s", flush=True)

    in_train = meta["hospital"].isin(args.train) & (meta["split"] == "train") & (meta["pre_onset"] == 1)
    # Early-stopping patients: a fixed 10% of train patients (hash of the id, not random).
    es = meta["patient_id"].map(lambda p: zlib.crc32(p.encode()) % 10 == 0)
    tr_rows = store.rows(in_train & ~es)
    va_rows = store.rows(in_train & es)
    pos = tr_rows[store.y[tr_rows].numpy() == 1]
    neg = tr_rows[store.y[tr_rows].numpy() == 0]
    print(f"train rows: {len(tr_rows):,} ({len(pos):,} positive) | early-stop rows: {len(va_rows):,}")

    model = BiLSTM(store.n_features, hidden=args.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss()

    best, best_ep, history = -1.0, -1, []
    for ep in range(args.epochs):
        model.train()
        n_neg = min(len(neg), int(args.neg_ratio * len(pos)))
        rows = np.concatenate([pos, rng.choice(neg, n_neg, replace=False)])
        rng.shuffle(rows)
        nb = int(np.ceil(len(rows) / args.batch))
        if args.max_batches:
            nb = min(nb, args.max_batches)
        t = time.time()
        tot = 0.0
        for b in range(nb):
            x, v, y = store.batch(rows[b * args.batch:(b + 1) * args.batch])
            loss = lossf(model(x, v), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        train_s = time.time() - t
        s = predict(model, store, va_rows)
        from sklearn.metrics import average_precision_score, roc_auc_score
        yv = store.y[va_rows].numpy()
        auprc, auroc = average_precision_score(yv, s), roc_auc_score(yv, s)
        history.append({"epoch": ep, "loss": tot / nb, "val_auprc": auprc, "val_auroc": auroc,
                        "train_sec": train_s, "batches": nb})
        print(f"epoch {ep}: loss {tot / nb:.4f} | val AUPRC {auprc:.4f} AUROC {auroc:.4f} "
              f"| {train_s / 60:.1f} min for {nb} batches", flush=True)
        if auprc > best:
            best, best_ep = auprc, ep
            torch.save(model.state_dict(), out_dir / "model.pt")
        elif ep - best_ep >= args.patience:
            print("early stop", flush=True)
            break

    # ---- evaluation on every hospital: threshold from its calibration scores ------
    model.load_state_dict(torch.load(out_dir / "model.pt"))
    ev_mask = meta["split"].isin(["cal", "test"])
    ev_rows = store.rows(ev_mask)
    t = time.time()
    scores = predict(model, store, ev_rows)
    print(f"scored {len(ev_rows):,} cal/test hours in {(time.time() - t) / 60:.1f} min", flush=True)
    ev = meta.iloc[ev_rows].reset_index(drop=True).assign(score=scores)
    ev.to_parquet(out_dir / "scores_cal_test.parquet", index=False)

    results, by_hour = [], []
    for hosp in sorted(meta["hospital"].unique()):
        cal_all = ev[(ev.hospital == hosp) & (ev.split == "cal")]
        test = ev[(ev.hospital == hosp) & (ev.split == "test")]
        for h in args.eval_hours:
            max_hour = h or None
            cal = cal_all[restrict_hours(cal_all, max_hour)]
            for rate in args.alert_rates:
                thr = threshold_for_alert_rate(cal["score"].to_numpy(), rate)  # label-free
                r = evaluate(test, test["score"].to_numpy(), thr, max_hour=max_hour)
                results.append({"model": args.name, "trained_on": "+".join(args.train),
                                "test_hospital": hosp, "eval_window": f"first {h}h" if h else "full stay",
                                "alert_rate": rate, "threshold": thr, **r})
        # Shortcut check at the full-stay 5% threshold.
        thr = threshold_for_alert_rate(cal_all[restrict_hours(cal_all, None)]["score"].to_numpy(), 0.05)
        by_hour.append(alarm_rate_by_stay_hour(test, test["score"].to_numpy(), thr)
                       .reset_index().assign(test_hospital=hosp))
    res = pd.DataFrame(results)
    res.to_csv(out_dir / "results.csv", index=False)
    bh = pd.concat(by_hour)
    bh.to_csv(out_dir / "alarm_rate_by_stay_hour.csv", index=False)
    json.dump({"args": vars(args), "history": history, "best_epoch": best_ep},
              open(out_dir / "run.json", "w"), indent=1)
    cols = ["test_hospital", "eval_window", "alert_rate", "auroc", "auprc",
            "patient_sensitivity", "median_lead_h", "alarms_per_patient_day", "hour_ppv"]
    print(res[res.alert_rate == 0.05][cols].to_string(index=False))
    print("Alarm rate by stay hour (5% full-stay threshold):")
    print(bh.to_string(index=False))
    print(f"total {(time.time() - t0) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
