"""Hierarchical-conformal baselines for a new site (groups = sites), from histograms only.

Each source site sends the histogram of its septic patients' scores (patient.client_histogram).
All thresholds are bin lower edges, so they alarm at least as often as the exact value.

hier_pool       CDF pooling (Dunn, Wasserman & Ramdas, JASA 2022): every site gets equal
                weight, whatever its size; threshold = alpha-quantile of the average CDF.
                Lee et al. (Prop. 1) show it equals HCP at alpha' = alpha + (1-alpha)/(m+1),
                so its finite-sample coverage is only >= 1 - alpha - (1-alpha)/(m+1).
hier_hcp        Hierarchical conformal prediction, HCP (Lee, Barber & Willett,
                arXiv:2306.06342v4, eq. 6, Theorem 1): each of the m source sites gets total
                weight 1/(m+1) spread equally over its patients, plus a point mass 1/(m+1) at
                the "never alarm" end; quantile level 1-alpha. For our reversed score
                (alarm if score >= t) this is: largest t with average source CDF
                P(score < t) <= (alpha*(m+1) - 1) / m. Guarantee >= 1-alpha for a patient from
                a new exchangeable site. If alpha*(m+1) < 1 the set is "alert everyone".
                Verified against an exact implementation in scripts/check_hcp.py.
hier_subsample  Repeated subsampling (Dunn et al.), in the form of Lee, Barber & Willett
                Sec. 2.3.4: draw one patient per site B times and average the B conformal
                p-values; equivalently HCP on the B*m drawn scores. Dunn et al. prove
                1 - 2*alpha; Lee et al. (Prop. 2) give 1 - alpha. Patients are drawn from the
                histograms (bin ids). (Earlier runs used the median of the B thresholds.)
"""
from __future__ import annotations

import numpy as np

from src.conformal.patient import BINS


def _avg_cdf(hists: list[np.ndarray]) -> np.ndarray:
    """Equal-weight average of the sites' CDFs, evaluated at each bin's upper edge."""
    return np.mean([np.cumsum(h) / h.sum() for h in hists if h.sum() > 0], axis=0)


def _quantile_edge(F: np.ndarray, target: float) -> float:
    """Largest bin edge t with  avg_k P_k(score < t) <= target  (alarm if score >= t).

    F[j] = average share of scores in bins 0..j. Equality is allowed (Q_{1-alpha} in Lee,
    Barber & Willett is inf{t : P(X <= t) >= 1-alpha}), so we stop at the first bin whose
    CDF EXCEEDS the target; t = its lower edge.
    """
    if target < 0:
        return -np.inf
    j = int(np.searchsorted(F, target + 1e-12, side="right"))   # first bin with F > target
    return float(BINS[min(j, len(BINS) - 2)])


def pooled_threshold(hists: list[np.ndarray], alpha: float) -> float:
    return _quantile_edge(_avg_cdf(hists), alpha)


def hcp_threshold(hists: list[np.ndarray], alpha: float) -> float:
    m = sum(h.sum() > 0 for h in hists)
    return _quantile_edge(_avg_cdf(hists), (alpha * (m + 1) - 1) / m)


def subsample_threshold(hists: list[np.ndarray], alpha: float, rng: np.random.Generator,
                        B: int = 200) -> float:
    hs = [h for h in hists if h.sum() > 0]
    m = len(hs)
    k = int(np.floor(alpha * (m + 1)))
    if k < 1:
        return -np.inf
    draws = np.stack([rng.choice(len(h), size=B, p=h / h.sum()) for h in hs])  # (m, B) bin ids
    # p-value averaging over the B subsamples = HCP on the pooled draws (each draw weight
    # 1/(B(m+1)), plus 1/(m+1) at "never alarm"): Lee, Barber & Willett, Sec. 2.3.4.
    F = np.cumsum(np.bincount(draws.ravel(), minlength=len(BINS) - 1)) / draws.size
    return _quantile_edge(F, (alpha * (m + 1) - 1) / m)
