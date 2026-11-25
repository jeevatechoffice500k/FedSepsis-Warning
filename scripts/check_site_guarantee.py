"""Simulation check of the site-level guarantee (docs/J1_site_guarantee.md, Theorem 1).

m+1 exchangeable sites: each site draws its own score distribution (Beta with random
parameters, i.e. strong between-site heterogeneity) and its own number of septic patients.
The first m are sources (histograms only); the last plays the new site. A site "fails" if
the share of its septic patients with score >= t is below 1 - alpha.
Theorem 1: P(fail) <= 1/(m+1) for fed_robust_l2o. fed_robust and fed_naive have no such bound.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.conformal.hierarchical import hcp_threshold  # noqa: E402
from src.conformal.patient import client_histogram, federated_threshold  # noqa: E402
from src.conformal.site_robust import coverage_from_hist, l2o_threshold, robust_level  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(1)
    rows = []
    print(f"{'m':>3} {'alpha':>5} {'bound':>6} | fail rate: naive  robust  robust_l2o  hcp | "
          f"non-septic proxy: mean t (robust, l2o, hcp)")
    for m in (3, 5, 10):
        for alpha in (0.1, 0.2):
            fails = {k: [] for k in ("naive", "robust", "l2o", "hcp")}
            ts = {k: [] for k in ("robust", "l2o", "hcp")}
            for _ in range(1500):
                ab = rng.uniform(0.5, 6, size=(m + 1, 2))
                sizes = rng.integers(15, 80, size=m + 1)
                hs = [client_histogram(rng.beta(a, b, size=n)) for (a, b), n in zip(ab, sizes)]
                src, new = hs[:m], hs[m]
                a = robust_level(src, alpha)
                t = {"naive": federated_threshold(src, alpha), "robust": federated_threshold(src, a),
                     "l2o": l2o_threshold(src, a), "hcp": hcp_threshold(src, alpha)}
                for k, v in t.items():
                    fails[k].append(coverage_from_hist(new, v) < 1 - alpha)
                for k in ts:
                    ts[k].append(t[k] if np.isfinite(t[k]) else 0.0)
            r = {k: np.mean(v) for k, v in fails.items()}
            rows.append({"m": m, "alpha": alpha, "bound": 1 / (m + 1), **{f"fail_{k}": v for k, v in r.items()},
                         **{f"mean_t_{k}": np.mean(v) for k, v in ts.items()}})
            print(f"{m:>3} {alpha:>5} {1 / (m + 1):>6.3f} | {r['naive']:.3f}  {r['robust']:.3f}  "
                  f"{r['l2o']:.3f}  {r['hcp']:.3f} | {np.mean(ts['robust']):.3f} "
                  f"{np.mean(ts['l2o']):.3f} {np.mean(ts['hcp']):.3f}"
                  + ("" if r["l2o"] <= 1 / (m + 1) + 2 * np.sqrt(0.25 / 1500) else "  <-- VIOLATION"))
    import pandas as pd
    pd.DataFrame(rows).to_csv(ROOT / "results" / "site_guarantee_sim.csv", index=False)


if __name__ == "__main__":
    main()
