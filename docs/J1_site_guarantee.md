# J1: a site-level sensitivity guarantee for a hospital that joins later

Code: `src/conformal/site_robust.py` (`robust_level`, `l2o_threshold`).
Simulation check: `scripts/check_site_guarantee.py`. 6-site study: method `fed_robust_l2o`
(zero-shot) and `min_l2o_k` (few-shot) in `scripts/conformal_sites.py`.

## Setting
- Sites j = 1..m+1. Site n is the new site; the other m are sources S.
- A fixed alert model gives each septic patient one score: the highest (2-hour-rule) score in
  the 48 h before onset. Site j's septic cohort gives a histogram H_j of these scores.
- Sensitivity of site j at threshold t: c_j(t) = share of site j's septic cohort with score >= t.
  "Site j meets the target" means c_j(t) >= 1 - alpha.
- For a set of sites R and a level a, T_R(a) is any threshold rule computed from {H_r : r in R}
  that is (i) symmetric in the sites of R and (ii) non-decreasing in a, with T_R(0) = -inf
  ("alert everyone"). Our federated histogram quantile (`patient.federated_threshold`) is one.
- G is a finite grid of levels in [0, alpha] containing 0 (we use steps of 0.0025).

**Assumption (site exchangeability).** (H_1, ..., H_{m+1}) is exchangeable. This holds, for
example, if sites are drawn i.i.d. from a population of hospitals, cohorts are drawn within each
site, and the alert model does not depend on these cohorts (hierarchical exchangeability, as in
Dunn et al. 2022 and Lee, Barber & Willett 2023).

## Procedure (uses only the sources' histograms)
1. Robust level: a* = max{ a in G : c_i(T_{S \ {i}}(a)) >= 1 - alpha for every source i }.
2. Zero-shot threshold: t* = min over sources l of T_{S \ {l}}(a*).
3. Few-shot (k labelled septic patients at the new site): t_k = min(t*, local conformal threshold).

## Theorem 1
Under site exchangeability, P( c_n(t*) >= 1 - alpha ) >= 1 - 1/(m+1).
The same holds for t_k, which also keeps the usual patient-level conformal guarantee from the
new site's own k patients.

## Proof
For sites j != l define
  B(j, l) = max{ a in G : c_j(T_{[m+1] \ {j,l}}(a)) >= 1 - alpha },
the largest level at which site j meets the target when the threshold comes from all sites
except j and l. It exists because a = 0 gives T = -inf and c_j = 1.

*Step 1: a* = min over sources i of B(i, n).* For a source i, S \ {i} = [m+1] \ {i, n}. Since T is
non-decreasing in a and c_i is non-increasing in t, the set of levels where source i meets the
target is {a in G : a <= B(i, n)}. Step 1 of the procedure takes the largest level allowed by
every source, which is the minimum of the B(i, n).

*Step 2: if the new site fails, then B(n, l) < B(l, n) for every source l.* Because t* is at most
each T_{S \ {l}}(a*) and c_n is non-increasing, failure c_n(t*) < 1 - alpha implies
c_n(T_{[m+1] \ {n,l}}(a*)) < 1 - alpha for every l. By monotonicity this means B(n, l) < a*.
By Step 1, a* <= B(l, n). Together, B(n, l) < B(l, n) for every source l.

*Step 3: at most one site can fail.* Let F_j be the event that site j fails when it plays the new
site (the procedure run with the other m sites as sources). By Step 2, F_j implies
B(j, l) < B(l, j) for all l != j. If F_j and F_k both held for j != k, we would have
B(j, k) < B(k, j) and B(k, j) < B(j, k), a contradiction. So 1{F_1} + ... + 1{F_{m+1}} <= 1.

*Step 4: exchangeability.* F_j is the same function of (H_j; the unordered set of the other
histograms) for every j, so P(F_1) = ... = P(F_{m+1}). Taking expectations in Step 3,
(m+1) P(F_n) <= 1.

For t_k <= t*, c_n(t_k) >= c_n(t*), so the bound carries over. QED.

## What the guarantee means and how it differs from HCP
- **Site-level, not patient-level.** HCP (Lee, Barber & Willett, Theorem 1) bounds the chance
  that a random patient from a new site is missed, averaged over sites. Theorem 1 bounds the
  chance that the new hospital as a whole falls below the target sensitivity. A clinical
  deployment is judged per hospital, so this is the guarantee a hospital joining later needs.
  In simulation (`check_site_guarantee.py`, 10 sources, 80% target), HCP's thresholds leave 24%
  of new sites below target even though its patient-level guarantee holds, while
  `fed_robust_l2o` stays under the 1/(m+1) bound.
- **Strength grows with the federation.** 1 - 1/(m+1) is 0.83 for 5 sources, 0.91 for 10 and
  0.95 for 19. With eICU's many hospitals the guarantee becomes strong.
- **Few-shot.** The minimum with the local threshold keeps Theorem 1 and adds the local
  patient-level guarantee.
- `fed_robust` (one threshold from all m sources at a*) is the practical version we used before.
  It usually alarms less than `fed_robust_l2o` and behaves similarly in simulation, but only the
  l2o version is covered by Theorem 1.

## Results in the 6-site study (3 seeds, m = 5, bound = 1/6 = 16.7%)
Share of splits where the new site is below target / non-septic patients alarmed:

| model | target | fed_naive | fed_robust | fed_robust_l2o (Thm 1) | min_l2o_k10 | HCP |
|---|---|---|---|---|---|---|
| J1 ensemble (tuned) | 80% | 48% / 53% | 15% / 65% | 12% / 67% | 6% / 72% | 0% / 84% |
| J1 ensemble (tuned) | 90% | 52% / 71% | 14% / 81% | 10% / 82% | 5% / 86% | 0% / 100% |
| FedAvg BiLSTM | 80% | 43% / 63% | 11% / 74% | 8% / 77% | 4% / 80% | 0% / 89% |

The provable threshold stays under the 16.7% bound in every model and target, at a cost of
about 2 more non-septic patients alarmed per 100 than `fed_robust`, and 17 fewer than HCP.

## Assumptions in the CinC 2019 study (state these honestly)
1. The six sites (hospital x ICU unit) are not a random sample of hospitals; units of the same
   hospital share practices.
2. The leave-one-site-out model is trained on the sources' training patients, so source sites
   can score better than a truly new site. This breaks exchangeability in the direction that
   makes new sites look worse. A strictly valid design trains the model on separate hospitals
   (possible with eICU).
3. Sources use their calibration half and the new site is evaluated on its test half; both are
   random 50% splits, which keeps the roles symmetric.
4. Thresholds are histogram bin edges; coverage is read exactly from the histograms.
