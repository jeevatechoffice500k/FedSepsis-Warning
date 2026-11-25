"""Local training and validation used by each federated client (one hospital).

Mirrors scripts/train_baseline.py so federated and centralized runs differ only in how
weights are combined: same model, same sampling (all positives + fresh negatives),
same early-stopping patients (fixed 10% of train patients by id hash).
FedProx adds (mu/2)*||w - w_global||^2 to the local loss.
"""
from __future__ import annotations

import zlib
from functools import lru_cache

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.fast_windows import WindowStore
from src.eval.report import predict


@lru_cache(maxsize=2)
def load_client(data_path: str, hospital: str, drop: tuple = ("ICULOS",)):
    """Load one hospital's train split; return store, training rows and early-stop rows."""
    store = WindowStore(data_path, hospitals=[hospital], splits="train", drop_features=drop)
    m = store.meta
    es = m["patient_id"].map(lambda p: zlib.crc32(p.encode()) % 10 == 0)
    pre = m["pre_onset"] == 1
    return store, store.rows(pre & ~es), store.rows(pre & es)


def sample_epoch(store, rows, rng, neg_ratio: float) -> np.ndarray:
    y = store.y[rows].numpy()
    pos, neg = rows[y == 1], rows[y == 0]
    n_neg = min(len(neg), int(neg_ratio * len(pos)))
    out = np.concatenate([pos, rng.choice(neg, n_neg, replace=False)])
    rng.shuffle(out)
    return out


def train_local(model, store, rows, epochs: int, lr: float, mu: float, batch: int,
                neg_ratio: float, seed: int, row_weight: np.ndarray | None = None) -> tuple[float, int]:
    """row_weight: optional per-row loss weight indexed by store row (FedWeight)."""
    rng = np.random.default_rng(seed)
    dev = next(model.parameters()).device      # train where the model already lives
    global_params = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    wt = None if row_weight is None else torch.from_numpy(row_weight.astype(np.float32))

    def lossf(logit, y, r):
        l = bce(logit, y)
        return l.mean() if wt is None else (l * wt[r].to(l.device)).mean()
    model.train()
    tot, n_batches, n_examples = 0.0, 0, 0
    for _ in range(epochs):
        ep_rows = sample_epoch(store, rows, rng, neg_ratio)
        n_examples += len(ep_rows)
        for b in range(0, len(ep_rows), batch):
            r = ep_rows[b:b + batch]
            x, v, y = (t.to(dev) for t in store.batch(r))
            loss = lossf(model(x, v), y, r)
            if mu > 0:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss = loss + 0.5 * mu * prox
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            n_batches += 1
    return tot / max(n_batches, 1), n_examples


def validate(model, store, rows) -> dict:
    if torch.cuda.is_available():
        model.to("cuda")
    s = predict(model, store, rows)
    model.to("cpu")
    y = store.y[rows].numpy()
    return {"val_auprc": float(average_precision_score(y, s)),
            "val_auroc": float(roc_auc_score(y, s)), "num-examples": int(len(rows))}


# ---------------------------------------------------------------------------------
# Differentially private local training, with the PATIENT as the privacy unit.
#
# Each step: every training patient is included independently with probability q
# (Poisson sampling); one pre-onset window is drawn per included patient; each
# patient's gradient is clipped to L2 norm <= clip; Gaussian noise N(0, (sigma*clip)^2)
# is added to the sum, which is divided by the expected batch size q*N.
# Because each patient contributes exactly one clipped gradient per step, the RDP
# accountant's guarantee holds per patient (not merely per hour), across all rounds.
# The window choice depends only on that patient's own data (a positive hour with
# probability pos_frac when the patient has any), so it does not weaken the guarantee.
# ---------------------------------------------------------------------------------

@lru_cache(maxsize=2)
def patient_rows(data_path: str, hospital: str):
    """Per training patient: all pre-onset rows and the positive (target=1) rows."""
    store, tr_rows, _ = load_client(data_path, hospital)
    pid = store.meta["patient_id"].to_numpy()[tr_rows]
    y = store.y[tr_rows].numpy()
    order = np.argsort(pid, kind="stable")
    pid, rows, y = pid[order], tr_rows[order], y[order]
    cuts = np.flatnonzero(pid[1:] != pid[:-1]) + 1
    all_rows = np.split(rows, cuts)
    pos_rows = [r[yy == 1] for r, yy in zip(all_rows, np.split(y, cuts))]
    return all_rows, pos_rows


def noise_for_epsilon(epsilon: float, delta: float, q: float, steps: int) -> float:
    if epsilon <= 0:          # 0 = no noise (control run with the same sampler)
        return 0.0
    from opacus.accountants.utils import get_noise_multiplier
    return float(get_noise_multiplier(target_epsilon=epsilon, target_delta=delta,
                                      sample_rate=q, steps=steps, accountant="rdp"))


def epsilon_spent(sigma: float, q: float, steps: int, delta: float) -> float:
    if sigma <= 0:
        return float("inf")
    from opacus.accountants import RDPAccountant
    acc = RDPAccountant()
    acc.history = [(sigma, q, steps)]
    return float(acc.get_epsilon(delta))


def train_local_dp(model, store, all_rows, pos_rows, steps: int, batch_patients: int,
                   sigma: float, clip: float, lr: float, pos_frac: float, seed: int,
                   micro: int = 512):
    from opacus import GradSampleModule

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        # Two hospitals share a 4 GB laptop GPU. Past this cap Windows silently pages
        # GPU memory to system RAM (100x slower); an explicit OOM error is better.
        torch.cuda.set_per_process_memory_fraction(0.45)
    model.to(dev)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    n = len(all_rows)
    q = batch_patients / n
    gsm = GradSampleModule(model, loss_reduction="sum")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    lossf = torch.nn.BCEWithLogitsLoss(reduction="sum")
    model.train()
    tot, used = 0.0, 0
    for _ in range(steps):
        idx = np.flatnonzero(rng.random(n) < q)
        if len(idx) == 0:      # empty Poisson batch: still a step for the accountant
            continue
        rows = np.array([
            rng.choice(pos_rows[i]) if len(pos_rows[i]) and rng.random() < pos_frac
            else rng.choice(all_rows[i]) for i in idx])
        # Per-patient gradients are computed in micro-batches to bound GPU memory; each
        # patient is still clipped individually and noise is added once per step, so
        # the update (and the privacy guarantee) is identical to one big batch.
        b = len(idx)
        sums = [torch.zeros_like(p) for p in params]
        step_loss = 0.0
        for c in range(0, b, micro):
            x, v, y = (t.to(dev) for t in store.batch(rows[c:c + micro]))
            loss = lossf(gsm(x, v), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            m = len(y)
            grads = [p.grad_sample.reshape(m, -1) for p in params]
            if clip > 0:
                norms = torch.cat(grads, 1).norm(dim=1)
                factor = (clip / (norms + 1e-6)).clamp(max=1.0)
            else:
                factor = torch.ones(m, device=dev)
            for s, p, g in zip(sums, params, grads):
                s += (g * factor[:, None]).sum(0).reshape(p.shape)
                p.grad_sample = None
            step_loss += loss.item()
        for s, p in zip(sums, params):
            if sigma > 0:
                s += torch.normal(0.0, sigma * clip, s.shape, generator=gen, device=dev)
            p.grad = s / (q * n)
        opt.step()
        tot += step_loss / b
        used += b
    gsm._close()
    model.to("cpu")        # weights go back to the server as CPU tensors
    return tot / max(steps, 1), used, q
