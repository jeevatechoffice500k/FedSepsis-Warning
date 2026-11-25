"""Site-robust federated conformal thresholds for a hospital that joins later.

Problem. A threshold calibrated on the federation's patients guarantees sensitivity
>= 1 - alpha for patients like those patients. A new site's septic patients can score
differently (other case mix, other practice), and the guarantee can silently fail there.

Method (server side, from score histograms only):
1. Leave-one-site-out inside the federation. For a candidate level a, each source
   site j is checked against the threshold calibrated on the OTHER sources at level a:
   cov_j(a) = share of site j's septic patients whose score >= that threshold.
2. Robust level. Choose the largest a <= alpha such that every source site reaches
   cov_j(a) >= 1 - alpha. Sites are treated as exchangeable draws from a population of
   hospitals, so a new site does as well as the worst of m sources with probability
   about 1 - 1/(m+1) (0.83 for 5 sources).
3. Zero-shot threshold for the new site: calibrate on all sources at level a.
4. Few-shot: once the new site has k labelled septic patients, use the lower (more
   alerting) of the zero-shot threshold and its own conformal threshold. The lower
   threshold alarms on a superset of patients, so it keeps the new site's own marginal
   guarantee and the site-level protection of step 3 at the same time.

Everything the server uses is the sites' histograms (see patient.client_histogram).
"""
from __future__ import annotations

import numpy as np

from src.conformal.patient import BINS, exact_threshold, federated_threshold


def coverage_from_hist(h: np.ndarray, t: float) -> float:
    """Share of a site's septic patients with score >= t, read off its histogram.

    Exact when t is a bin edge, which is what federated_threshold returns.
    """
    if not np.isfinite(t):
        return 1.0
    i = int(np.searchsorted(BINS, t, side="left"))
    n = h.sum()
    return float(h[i:].sum() / n) if n else float("nan")


def robust_level(hists: list[np.ndarray], alpha: float, step: float = 0.0025) -> float:
    """Largest level a <= alpha at which every source site meets 1 - alpha when the
    threshold comes from the other sources."""
    for a in np.arange(alpha, 0, -step):
        ok = True
        for j, h in enumerate(hists):
            others = [g for i, g in enumerate(hists) if i != j]
            if coverage_from_hist(h, federated_threshold(others, a)) < 1 - alpha:
                ok = False
                break
        if ok:
            return float(a)
    return 0.0          # no level works: alert on everyone


def l2o_threshold(hists: list[np.ndarray], a: float) -> float:
    """Provable zero-shot threshold: the lowest of the m leave-one-source-out thresholds
    at the robust level a (see docs/J1_site_guarantee.md, Theorem 1).

    With a = robust_level(hists, alpha) and m exchangeable source sites, the new site's
    sensitivity is >= 1 - alpha with probability >= 1 - 1/(m+1)."""
    return min(federated_threshold([g for i, g in enumerate(hists) if i != l], a)
               for l in range(len(hists)))


def zero_shot_threshold(hists: list[np.ndarray], alpha: float) -> tuple[float, float]:
    a = robust_level(hists, alpha)
    return federated_threshold(hists, a), a


def few_shot_threshold(t_zero_shot: float, local_scores: np.ndarray, alpha: float) -> float:
    return min(t_zero_shot, exact_threshold(local_scores, alpha))
