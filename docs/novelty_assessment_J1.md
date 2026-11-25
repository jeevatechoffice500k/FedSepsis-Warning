# Novelty assessment: site-robust federated conformal alerting (J1)

Date: 2026-11-23. Search: OpenAlex, about 20 queries over 6 rounds. The queries covered federated conformal prediction, hierarchical and grouped conformal, multi-source and domain-generalization conformal, unseen clients, and conformal or risk-controlled clinical alarms and sepsis. Semantic Scholar was rate-limited and scite required a paid plan. Before submission, re-check arXiv for papers from the last 3 months.

## Decision

```json
{
  "decision": "novel (as an applied clinical-methods contribution); not novel enough as a pure ML-methods paper without a formal guarantee and hierarchical-conformal baselines",
  "confidence": "medium",
  "justification": "No paper found gives a patient-level sensitivity guarantee for early-warning alerts that stays valid when a new hospital joins a federation, with zero or few labels from that hospital and only histograms shared. However, each building block exists: federated conformal quantiles from aggregated scores or sketches (Lu 2023; Humbert 2023; FCPJS 2026); coverage for a new group under hierarchical exchangeability (Dunn 2022; Lee, Barber & Willett 2026); and uniform coverage across several source distributions (Multi-Distribution Robust CP, ICML 2026). A harsh reviewer could call the zero-shot step 'hierarchical conformal, federated through histograms' unless we prove a site-level guarantee and show it is more efficient than those baselines."
}
```

## Closest papers and how J1 differs

| Paper | What it does | Difference from J1 |
|---|---|---|
| Lu et al., *Federated Conformal Predictors for Distributed UQ*, ICML 2023 | Federated conformal prediction under partial exchangeability; quantile over all clients' scores | Covers clients already in the federation. Our "naive federated" baseline is essentially this, and we show it fails at a new site (3–4 of 6 sites below target). |
| Humbert et al., *One-Shot Federated Conformal Prediction*, ICML 2023 (+ 2024 follow-up) | Quantile-of-quantiles in a single communication round | Same communication idea as our histograms, but no new-site guarantee. |
| Plassier et al., *CP for Federated UQ under Label Shift*, ICML 2023; *Efficient CP under Data Heterogeneity*, AISTATS 2024 | Weighted, personalized prediction sets per agent | Need a model of each agent's shift; they don't target a joining site with no labels. |
| FCPJS, *Valid and Efficient UQ for Federated Joint Shift*, UAI 2026 | Server builds a sketch of score distributions; each client reweights against it | Closest federated work. It reweights using the client's own calibration data; our zero-shot setting has no labels at the new site. **Must be cited and discussed.** |
| GC-FCP, *Federated CP with Group-Conditional Guarantee*, UAI 2026; *Personalized FCP with Localization*, NeurIPS 2025 | Group- or client-conditional coverage over prespecified groups or clients | Groups must be known and present at calibration. |
| Dunn, Wasserman & Ramdas, *Two-Layer Hierarchical Models*, JASA 2022; Lee, Barber & Willett, *Distribution-free Inference with Hierarchical Data*, 2026 | Conformal coverage for a **new group** when groups are exchangeable (CDF pooling, subsampling) | **The main threat.** Same assumption as our site-level argument, but centralized, without a federated protocol, few-shot combination or clinical alarm setting. **These must be implemented as baselines.** |
| *Multi-Distribution Robust Conformal Prediction*, ICML 2026 | Prediction sets valid for every source distribution (max-p aggregation) | The test point comes from a known source or a mixture of sources, not an unseen site. Our robust level enforces something similar on sources, then extends it to a new site. |
| COMPOSER (Shashikumar et al.), npj Digit Med 2021 | Conformal OOD detection makes a sepsis model abstain ("I don't know") to cut false alarms | Conformal is used for rejection, not for a sensitivity guarantee; not federated. **Must be cited**, since it's the best-known "conformal + sepsis" paper. |
| Learn-then-Test for seizure prediction, Front Neurosci 2023 | Risk control of the false-alarm rate | Closest "guaranteed alarm calibration" in a clinical setting; single site, controls false alarms rather than sensitivity. |
| Federated sepsis models (e.g. PLOS Digit Health 2023 on EHR heterogeneity; Sci Rep 2026 hybrid FL) | Federated sepsis or mortality prediction | No conformal guarantee and no new-site analysis. |

## What is new in J1 (claims we can defend)

1. **Problem formulation:** a patient-level sensitivity guarantee for early-warning alerts ("≥1−α of septic patients alerted within 48 h before onset") that must hold at a **hospital that joins later**. The score is the patient's maximum over the window, so correlated hours don't break exchangeability.
2. **Protocol:** zero-shot, using site histograms only (no new-site labels), and few-shot, taking the minimum of the robust threshold and k local labels. The few-shot rule keeps both guarantees.
3. **Empirical finding:** naive federated calibration silently fails at new sites, and fails *more* with a better model (BiLSTM+XGBoost: 4 of 6 sites below target). This is a useful warning for clinical federations.
4. **Joint study** with DP-SGD, alarm burden counted as episodes, and a persistence rule, under leave-one-site-out evaluation.

## Must-do before submission (to survive review)

1. **Formal guarantee.** State the site-level result: if the m+1 sites' coverage curves are exchangeable, then P(new site's coverage ≥ 1−α) ≥ 1 − c/(m+1). Because the threshold is computed leave-one-site-out, expect a jackknife+-style constant (c = 1 or 2). Prove it, or state it as an approximation with an honest empirical check.
2. **Hierarchical-conformal baselines.** Add Dunn et al. CDF pooling (equal weight per site, computable from histograms, so federable) and repeated subsampling (one patient per site), and Lee, Barber & Willett. Show where the robust level is valid but less conservative, or say honestly where it is not.
3. **Cite and contrast:** FCPJS (UAI 2026), Multi-Distribution Robust CP (ICML 2026), COMPOSER, and Lu / Humbert / Plassier.
4. **More real sites:** eICU (about 200 hospitals) turns "6 units inside 2 hospitals" into a real new-hospital study and gives m large enough for the site-level guarantee to be meaningful.
5. **Fresh arXiv sweep** just before submission. This area is moving fast (several 2026 papers).

## Update 2026-11-24: hierarchical baselines verified
HCP was checked against Lee, Barber & Willett (arXiv:2306.06342v4, eq. 6, Theorem 1) with an exact
implementation (`scripts/check_hcp.py`): 0 mismatches beyond one histogram bin after fixing a tie
rule. Repeated subsampling now follows their Sec. 2.3.4 form (p-value averaging, equal to HCP on
resampled draws). J1 ensemble, 3 seeds, 80% target: HCP and subsampling reach 0% of splits below
target but alarm 84% of non-septic patients (our site-robust rule: 65% with 15% below; few-shot
k=10: 70% with 8%). At 90% with 5 source sites both alert everyone. CDF pooling (Dunn) under-covers
(47% below), as Lee et al.'s Prop. 1 predicts. So the trade-off to report is guaranteed but
costly (HCP) versus much lower alarm burden with a small, measured risk (ours), and the few-shot
rule closes most of the gap.

## Suggested framing

"Federated conformal alerting with a site-level guarantee: valid early-warning sensitivity for hospitals that join later." Position it as a two-level conformal method (patients within sites, sites within the federation). It is implemented with histograms only and evaluated for sepsis with privacy (DP) and alarm burden. Target venues: JAMIA, JBI or JBHI, or CHIL/ML4H. Add the theorem and the eICU validation for a stronger venue.
