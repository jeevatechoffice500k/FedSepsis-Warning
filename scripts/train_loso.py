"""Leave-one-site-out FedAvg models for the new-site conformal study.

For each of the 6 sites (hospital x ICU unit), train FedAvg on the other 5 sites and
score every calibration/test patient of all sites. The left-out site plays the hospital
that joins the federation later: the model never saw any of its patients.

FedAvg is run inside one process (sites trained one after another, then the
example-weighted average), the same algorithm as the Flower runs; this keeps memory low
enough for 5 clients on the laptop. Best round = example-weighted validation AUPRC on
the source sites' early-stopping patients (never the left-out site).

Note: features use the per-hospital normaliser fitted on all of that hospital's training
patients, so the left-out site's training patients contributed to feature means/SDs
(not to the model or labels).

Usage: python scripts/train_loso.py [--rounds 8] [--sites A-SICU ...]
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
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.fast_windows import WindowStore  # noqa: E402
from src.data.sites import SITES, patient_sites  # noqa: E402
from src.eval.report import predict  # noqa: E402
from src.federated.task import train_local  # noqa: E402
from src.models.bilstm import BiLSTM  # noqa: E402

DATA = ROOT / "data" / "processed" / "cinc2019" / "windows_ready.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--sites", nargs="+", default=SITES, help="sites to leave out, one model each")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--fedweight", action="store_true",
                    help="FedWeight baseline: re-weight source patients toward the left-out site")
    ap.add_argument("--lam", type=float, default=1.0, help="FedWeight exponent lambda")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)

    site_of = patient_sites()
    tr = WindowStore(DATA, splits="train", drop_features=["ICULOS"])
    m = tr.meta
    tr_site = m["patient_id"].map(site_of).to_numpy()
    es = m["patient_id"].map(lambda p: zlib.crc32(p.encode()) % 10 == 0).to_numpy()
    pre = (m["pre_onset"] == 1).to_numpy()
    train_rows = {s: np.flatnonzero(pre & ~es & (tr_site == s)) for s in SITES}
    val_rows = {s: np.flatnonzero(pre & es & (tr_site == s)) for s in SITES}
    ev = WindowStore(DATA, splits=["cal", "test"], drop_features=["ICULOS"])
    ev_all = np.arange(len(ev.meta))
    print({s: (len(train_rows[s]), len(val_rows[s])) for s in SITES}, flush=True)

    prefix = "loso_"
    if args.fedweight:
        # One VAE per site on its own training patients' features (no labels). The left-out
        # site's VAE plays p_tau; each source's VAE plays p_k.
        from src.federated.fedweight import fit_vae, log_density, patient_means, patient_weights
        prefix = "loso_fw_" if args.lam == 1.0 else f"loso_fw{args.lam:g}_"
        pid = m["patient_id"].to_numpy()
        pm = patient_means(tr.X.numpy(), pid)
        p_site = pm.index.map(site_of).to_numpy()
        vae = {s: fit_vae(pm.to_numpy()[p_site == s], seed=args.seed * 100 + i) for i, s in enumerate(SITES)}
        logp = {s: log_density(vae[s], pm.to_numpy()) for s in SITES}     # every patient under every VAE
        row_of_patient = pm.index.get_indexer(pid)
        print("FedWeight: site VAEs fitted", flush=True)

    for left in args.sites:
        t0 = time.time()
        sources = [s for s in SITES if s != left]
        row_w = None
        if args.fedweight:
            pw = np.ones(len(pm))
            for s in sources:
                k = p_site == s
                pw[k] = patient_weights(logp[left][k], logp[s][k], lam=args.lam)
            row_w = pw[row_of_patient]
            ess = {s: float(pw[p_site == s].sum() ** 2 / (pw[p_site == s] ** 2).sum() / (p_site == s).sum())
                   for s in sources}
            print(f"[{left}] FedWeight effective sample size share: "
                  + ", ".join(f"{s} {v:.2f}" for s, v in ess.items()), flush=True)
        name = f"{prefix}{left}" if args.seed == 0 else f"{prefix}s{args.seed}_{left}"
        out = ROOT / "experiments" / name
        out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(args.seed)
        model = BiLSTM(tr.n_features).to(dev)
        glob = {k: v.detach().clone() for k, v in model.state_dict().items()}
        best, best_state, hist = -1.0, None, {}
        for rnd in range(1, args.rounds + 1):
            states, ns = [], []
            for i, s in enumerate(sources):
                model.load_state_dict(glob)
                _, n = train_local(model, tr, train_rows[s], epochs=1, lr=1e-3, mu=0.0, batch=512,
                                   neg_ratio=10.0, seed=args.seed * 1000 + rnd * 10 + i,
                                   row_weight=row_w)
                states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
                ns.append(n)
            w = np.array(ns, float) / sum(ns)
            glob = {k: sum(st[k] * wi for st, wi in zip(states, w)) for k in states[0]}
            model.load_state_dict(glob)
            aps, nv = [], []
            for s in sources:
                y = tr.y[val_rows[s]].numpy()
                # FedWeight: importance-weighted val AUPRC = label-free estimate for the new site
                sw = None if row_w is None else row_w[val_rows[s]]
                aps.append(average_precision_score(y, predict(model, tr, val_rows[s]), sample_weight=sw))
                nv.append(len(y) if sw is None else sw.sum())
            val = float(np.average(aps, weights=nv))
            hist[rnd] = {"val_auprc": val, **{f"val_auprc_{s}": a for s, a in zip(sources, aps)}}
            if val > best:
                best, best_round = val, rnd
                best_state = {k: v.detach().cpu().clone() for k, v in glob.items()}
            print(f"[{left}] round {rnd}: val AUPRC {val:.4f}", flush=True)

        torch.save(best_state, out / "model.pt")
        model.load_state_dict(best_state)
        model.to(dev)
        scores = ev.meta.assign(score=predict(model, ev, ev_all),
                                site=ev.meta["patient_id"].map(site_of).to_numpy())
        scores.to_parquet(out / "scores_cal_test.parquet", index=False)
        json.dump({"left_out": left, "sources": sources, "best_round": best_round,
                   "val_history": hist, "rounds": args.rounds, "seed": args.seed,
                   "fedweight": args.fedweight, "lam": args.lam if args.fedweight else None},
                  open(out / "run.json", "w"), indent=1)
        print(f"[{left}] best round {best_round} (val AUPRC {best:.4f}), "
              f"{(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
