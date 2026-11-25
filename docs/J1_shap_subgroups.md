# J1 explainability and subgroup checks (2026-11-24)

Model: J1 ensemble = FedAvg BiLSTM + tuned federated XGBoost (hospital level: fedavg*, fedxgb_t*;
new-site study: loso_enst*). 3 seeds. Test split, first 72 h of stay, CPU only.
Scripts: `scripts/shap_analysis.py`, `scripts/subgroup_analysis.py`. Logs in `logs/`.

## Explainability
Sample: 1,000 positive + 1,000 negative pre-onset test hours.
XGBoost = exact TreeSHAP; BiLSTM = integrated gradients over the 48 h window (zero baseline).
Importance = share of mean |attribution|, grouped into 38 clinical variables.

- Top variables, both models: HR, Temp, FiO2, Resp, WBC, BUN, Creatinine. These are the vital
  signs and labs of SIRS/qSOFA/SOFA, so the models use clinically sensible signals.
- XGBoost also leans on Lactate, Bilirubin and Platelets (SOFA organ labs) and on HospAdmTime
  (time from hospital to ICU admission, 8% share, the largest single variable). HospAdmTime
  is an admission-pathway proxy and may not transfer between hospitals; flag as a limitation.
- Agreement between the models: Spearman 0.57 over 38 variables.
  Stability: 9/10 (XGBoost) and 8/10 (BiLSTM) top-10 variables are shared by all 3 seeds.
- Measurement process matters: "time since last measured" carries 45% (BiLSTM) and 28%
  (XGBoost) of attribution, and the BiLSTM's measured-flags 13%. Part of the signal is
  *how often clinicians measure*, a known CinC 2019 effect (informative missingness).
  It can shift between hospitals, which is one reason the site-robust threshold is needed.
- BiLSTM time profile: 60% of attribution comes from the last 6 h, 86% from the last 24 h.

Files: results/shap_inputs.csv, shap_variables.csv, shap_types.csv, bilstm_attr_by_lag.csv;
figures/shap_top_variables.png, shap_xgb_beeswarm.png, bilstm_attr_by_lag.png.

## Subgroups
Groups: sex, age band (<50, 50-64, 65-79, 80+), ICU unit (MICU, SICU, unknown), hospital.

### A. One threshold per hospital (in-sample, 80% patient sensitivity), hospital-level model
- Hourly AUROC 0.76-0.85 in every subgroup. Lower for age 65-79 (0.79 A, 0.78 B) and for
  the lower-AUROC unit in each hospital (A-MICU 0.77, B-SICU 0.76).
- Sensitivity at the shared threshold varies: age 65-79 gets 0.78 (A) / 0.75 (B); women 0.84
  (A) but 0.76 (B); A-SICU only 0.54 (n = 29 septic patients, so a wide interval).
- Non-septic alarmed: 39-46% in most groups; MICU higher (50-56%).

### B. New-site conformal guarantee by subgroup (6 left-out sites x 100 repeats x 3 seeds)
| target | method | subgroups meeting target | lowest subgroup |
|---|---|---|---|
| 80% | fed_naive | 4 of 11 | unit unknown 0.75, age 65-79 0.77, women 0.77 |
| 80% | fed_robust (proposed) | 11 of 11 | age 65-79 0.84, women 0.84 |
| 80% | min_robust_k10 (proposed) | 11 of 11 | women 0.87 |
| 90% | fed_naive | 5 of 11 | age 65-79 0.87, women 0.87 |
| 90% | fed_robust (proposed) | 11 of 11 | women 0.93 |
| 90% | min_robust_k10 (proposed) | 11 of 11 | women 0.95 |

The naive federated threshold under-covers women, patients aged 65-79 and the unknown-unit
group at a new site. The proposed thresholds meet the target in every subgroup. Coverage is
pooled over sites (marginal), not guaranteed per site-and-subgroup. The cost is more alarms
(non-septic alarmed 62-89% depending on target and method).
Women have the lowest coverage under every method: a consistent, small gap worth reporting.

Files: results/subgroups_hospital.csv, results/subgroups_conformal.csv;
figures/subgroup_conformal_coverage.png, subgroup_hospital.png.
