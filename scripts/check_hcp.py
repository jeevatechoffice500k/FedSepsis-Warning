"""Check src/conformal/hierarchical.py against Lee, Barber & Willett (arXiv:2306.06342v4).

Their HCP threshold (eq. 6) for an upper-tail score s, with K1 calibration groups:
    T = Q_{1-alpha}( sum_k sum_i 1/((K1+1) N_k) delta_{s_ki} + 1/(K1+1) delta_{+inf} )
Our score is the reverse (alarm if score >= t), so we apply eq. 6 to s = -score and alarm
if -score <= T, i.e. t = -T. This script computes t exactly from raw scores and compares
it with our histogram version (which may only be lower = more conservative, by < 1 bin).
Same for CDF pooling (their Prop. 1).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.conformal.hierarchical import hcp_threshold, pooled_threshold  # noqa: E402
from src.conformal.patient import BINS, client_histogram  # noqa: E402


def weighted_quantile(values, weights, q):
    """Q_q(P) = inf{t : P(X <= t) >= q} for a discrete distribution."""
    o = np.argsort(values, kind="stable")
    v, c = values[o], np.cumsum(weights[o])
    j = np.searchsorted(c, q - 1e-12)
    return v[j] if j < len(v) else np.inf


def hcp_exact(groups, alpha):
    K1 = len(groups)
    vals = np.concatenate([-g for g in groups] + [[np.inf]])
    w = np.concatenate([np.full(len(g), 1 / ((K1 + 1) * len(g))) for g in groups] + [[1 / (K1 + 1)]])
    return -weighted_quantile(vals, w, 1 - alpha)


def pool_exact(groups, alpha):
    K1 = len(groups)
    vals = np.concatenate([-g for g in groups])
    w = np.concatenate([np.full(len(g), 1 / (K1 * len(g))) for g in groups])
    return -weighted_quantile(vals, w, 1 - alpha)


def main() -> None:
    rng = np.random.default_rng(0)
    width = BINS[1] - BINS[0]
    worst = {"hcp": 0.0, "pool": 0.0}
    bad, neg = 0, {"hcp": 0, "pool": 0}
    for trial in range(2000):
        m = int(rng.integers(2, 12))
        groups = [rng.beta(rng.uniform(1, 5), rng.uniform(1, 5), size=int(rng.integers(5, 120)))
                  for _ in range(m)]
        hists = [client_histogram(g) for g in groups]
        for a in (0.05, 0.1, 0.2, 0.3):
            for name, ours, exact in (("hcp", hcp_threshold(hists, a), hcp_exact(groups, a)),
                                      ("pool", pooled_threshold(hists, a), pool_exact(groups, a))):
                if np.isinf(exact) or np.isinf(ours):
                    bad += not (np.isinf(exact) and np.isinf(ours))
                    continue
                gap = exact - ours            # must be in [0, 1 bin): ours alarms at least as often
                if not (-1e-12 <= gap < width + 1e-12):
                    bad += 1
                    neg[name] += gap < -1e-12
                worst[name] = max(worst[name], gap)
    print(f"mismatches: {bad} (of {2000 * 4 * 2} checks); largest gap in bins: "
          f"hcp {worst['hcp'] / width:.2f}, pool {worst['pool'] / width:.2f}; "
          f"ours LESS conservative than exact (invalid): {neg}")
    # Coverage check of the exact definition (Theorem 1): new group drawn like the others.
    for a in (0.1, 0.2):
        hit = []
        for _ in range(4000):
            params = rng.uniform(1, 5, size=(6, 2))
            gs = [rng.beta(p, q, size=int(rng.integers(5, 60))) for p, q in params]
            t = hcp_threshold([client_histogram(g) for g in gs[:5]], a)
            hit.append(rng.choice(gs[5]) >= t)
        print(f"alpha {a}: simulated new-group coverage {np.mean(hit):.3f} (guarantee >= {1 - a:.2f})")


if __name__ == "__main__":
    main()
