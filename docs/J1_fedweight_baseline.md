# Published federated sepsis baseline: FedWeight (2026-11-24)

FedWeight (Zhu et al., npj Digital Medicine 2025, doi:10.1038/s41746-025-01661-8),
reimplemented from the paper in `src/federated/fedweight.py` and
`scripts/train_loso.py --fedweight`. Leave-one-site-out, 6 sites, 3 seeds, same BiLSTM and
training budget as our FedAvg models. Comparison: `scripts/compare_fedweight.py`.

Implementation choices (state these in the paper):
- The new (left-out) site fits a VAE on its own unlabelled training patients. Each source site fits
  its own VAE. Source patients are weighted by (p_new / p_source)^lambda, with lambda = 1.
- One weight per patient, from the patient's mean of the 108 inputs (the paper aggregates over time).
- Log-ratios are centred and clipped to ±3 per site and the weights normalised to mean 1 (our
  stabilisation; not in the paper). Effective sample size stayed about 45% per source site.
- Model selection by importance-weighted source validation AUPRC. The paper tuned on target
  validation labels; our zero-shot setting has none, so FedWeight was not tuned per target.
- Pan et al. (Patterns 2024) adaptive FL was not run: it needs a site-specific model part that a
  new site does not have. Cite it in Related Work.

## Results at the new site (3 seeds)
Discrimination (first 72 h, mean over 6 left-out sites, ± 95% CI):

| model | AUROC | AUPRC |
|---|---|---|
| FedAvg BiLSTM | 0.747 ± 0.012 | 0.043 |
| FedWeight BiLSTM | 0.734 ± 0.018 | 0.039 |
| J1 ensemble (BiLSTM + tuned fed XGBoost) | 0.778 ± 0.013 | 0.051 |

Conformal study (2-hour rule): splits below target / worst site / non-septic patients alarmed:

| target | threshold | FedAvg | FedWeight | J1 ensemble |
|---|---|---|---|---|
| 80% | naive federated | 43% / 0.71 / 63% | 33% / 0.72 / 72% | 48% / 0.69 / 53% |
| 80% | site-robust (ours) | 11% / 0.81 / 74% | 7% / 0.83 / 86% | 15% / 0.77 / 65% |
| 80% | few-shot k=10 (ours) | 6% / 0.86 / 78% | 4% / 0.87 / 88% | 8% / 0.85 / 70% |
| 90% | naive federated | 45% / 0.83 / 78% | 39% / 0.81 / 85% | 52% / 0.85 / 71% |
| 90% | site-robust (ours) | 9% / 0.91 / 88% | 7% / 0.92 / 93% | 14% / 0.91 / 81% |

## Takeaways
1. Adapting the *model* to the new site does not fix the *threshold*: with the naive federated
   threshold, FedWeight still misses the sensitivity target in 33-39% of splits.
2. Our thresholds fix it for every model, including FedWeight (4-7% of splits below target).
   The method is model-agnostic and complements FedWeight rather than competing with it.
3. FedWeight did not improve new-site discrimination here (AUROC 0.734 vs 0.747), so it reaches
   the target only by alarming more non-septic patients (86-93% vs 65-81% for the J1 ensemble).
4. Fairness caveat: FedWeight was built for eICU with drug features and tuned on target labels;
   with 6 sites inside 2 hospitals the covariate shift may be too small for reweighting to help.
