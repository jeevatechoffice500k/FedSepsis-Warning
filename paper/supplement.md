---
title: "Supplementary material: Federated sepsis early warning with a site-level sensitivity guarantee for hospitals that join later"
---

This supplement gives the input variables, additional results and checks that support the main text. Tables and figures are numbered S1, S2 and so on. All values are means over three seeds unless stated otherwise.

# S1. Input variables

Table S1 lists the 34 time-varying variables and the plausible ranges used for clipping. Each variable gives three model inputs (carried-forward value, measured flag, hours since last measurement). Static inputs are age, sex, MICU flag, SICU flag, unknown-unit flag and hours from hospital to ICU admission.

: Table S1. Time-varying input variables.

| Variable | Type | Clipping range |
|--------------------|--------------|--------------------|
| HR | Vital sign | 20 to 250 |
| O2Sat | Vital sign | 50 to 100 |
| Temp | Vital sign | 25 to 45 |
| SBP | Vital sign | 40 to 300 |
| MAP | Vital sign | 20 to 250 |
| DBP | Vital sign | 10 to 200 |
| Resp | Vital sign | 2 to 80 |
| EtCO2 | Vital sign | 5 to 100 |
| BaseExcess | Laboratory | -40 to 40 |
| HCO3 | Laboratory | 2 to 60 |
| FiO2 | Laboratory | 0.21 to 1.0 |
| pH | Laboratory | 6.5 to 8.0 |
| PaCO2 | Laboratory | 5 to 150 |
| SaO2 | Laboratory | 20 to 100 |
| AST | Laboratory | 1 to 15000 |
| BUN | Laboratory | 1 to 300 |
| Alkalinephos | Laboratory | 5 to 3000 |
| Calcium | Laboratory | 2 to 20 |
| Chloride | Laboratory | 60 to 150 |
| Creatinine | Laboratory | 0.1 to 25 |
| Bilirubin_direct | Laboratory | 0 to 40 |
| Glucose | Laboratory | 10 to 1500 |
| Lactate | Laboratory | 0.1 to 30 |
| Magnesium | Laboratory | 0.3 to 10 |
| Phosphate | Laboratory | 0.3 to 20 |
| Potassium | Laboratory | 1 to 12 |
| Bilirubin_total | Laboratory | 0.1 to 60 |
| TroponinI | Laboratory | 0 to 500 |
| Hct | Laboratory | 5 to 75 |
| Hgb | Laboratory | 2 to 25 |
| PTT | Laboratory | 10 to 250 |
| WBC | Laboratory | 0.1 to 200 |
| Fibrinogen | Laboratory | 20 to 1500 |
| Platelets | Laboratory | 1 to 2000 |

Figure S1 shows how the training target, the patient-level warning window and the evaluation window are placed around the onset of one septic patient.

![Figure S1. Labelling and evaluation windows for one septic patient. The challenge label turns positive 6 h before onset; the model is trained to flag these hours, the warning score of the patient is the highest two-hour alert score in the 48 h before onset, and hours at or after onset or after 72 h of stay are not evaluated.](figures/figS_label_timeline.png){width=6.3in}

# S2. Federated XGBoost tuning

A random search over 60 configurations was run with hospital clients. Selection used federated validation AUPRC on a fixed 10% of each client's training patients; test AUROC is shown only for information. The search space was depth {3, 4, 6, 8}, minimum child weight {5, 20, 50, 100}, lambda {1, 5, 20}, subsample {0.6, 0.8, 1.0}, column sample {0.4, 0.6, 0.8}, learning rate {0.05, 0.1, 0.2}, trees per client per round {5, 10, 20} and negatives per positive {5, 10, 30}. Table S2 lists the ten best configurations. The correlation between validation AUPRC and test AUROC was 0.16 at hospital A and 0.00 at hospital B, so tuning had little leverage.

: Table S2. Ten best federated XGBoost configurations by validation AUPRC, best first (the first was used). MCW: minimum child weight; Subs.: subsample; Col.: column sample; LR: learning rate; Trees: trees per client per round; Neg.: negatives per positive; AUROC: test, first 72 h.

| Depth | MCW | Lambda | Subs. | Col. | LR | Trees | Neg. | Val. AUPRC | AUROC A | AUROC B |
|-------|--------|--------|-------|------|------|-------|------|----------|---------|---------|
| 6 | 20 | 1.0 | 1.0 | 0.4 | 0.05 | 10 | 30 | 0.0583 | 0.777 | 0.816 |
| 8 | 20 | 20.0 | 0.6 | 0.4 | 0.2 | 10 | 10 | 0.0578 | 0.768 | 0.808 |
| 3 | 20 | 5.0 | 0.6 | 0.8 | 0.2 | 10 | 30 | 0.0555 | 0.775 | 0.799 |
| 4 | 5 | 1.0 | 1.0 | 0.4 | 0.2 | 5 | 10 | 0.0549 | 0.759 | 0.805 |
| 3 | 50 | 1.0 | 1.0 | 0.8 | 0.05 | 20 | 10 | 0.0540 | 0.761 | 0.804 |
| 8 | 100 | 5.0 | 1.0 | 0.6 | 0.2 | 20 | 10 | 0.0530 | 0.779 | 0.816 |
| 4 | 5 | 20.0 | 0.8 | 0.4 | 0.1 | 10 | 10 | 0.0528 | 0.775 | 0.818 |
| 4 | 20 | 1.0 | 0.8 | 0.8 | 0.2 | 5 | 30 | 0.0528 | 0.754 | 0.811 |
| 8 | 50 | 20.0 | 0.6 | 0.8 | 0.2 | 5 | 30 | 0.0527 | 0.772 | 0.813 |
| 4 | 100 | 1.0 | 0.6 | 0.8 | 0.05 | 10 | 5 | 0.0522 | 0.771 | 0.814 |

Figure S2 plots every configuration and shows that validation AUPRC barely ranks configurations by test AUROC.

![Figure S2. Validation AUPRC is a weak guide to test AUROC for federated XGBoost. Each point is one of the 60 configurations; the star marks the selected one.](figures/figS_tuning.png){width=6.3in}

# S3. Discrimination at the participating hospitals

Figure S3 gives the ROC and precision-recall curves behind Table 4 of the main text for one seed, and Figure S4 splits the hourly AUROC by hour of stay. Precision is low for every model because only about 1% of evaluated hours are positive. Discrimination is highest in the first two days of stay and falls in later hours, which is one reason the evaluation is limited to the first 72 h.

![Figure S3. The proposed ensemble matches or exceeds central training at both hospitals, while each local model loses discrimination at the other hospital. ROC (top) and precision-recall (bottom) curves on test patients, first 72 h, seed 0; AUROC in brackets. Grey lines: chance level and positive rate.](figures/figS_roc_pr.png){width=6.3in}

![Figure S4. Discrimination is highest early in the stay and lowest after 72 h. Hourly AUROC within bands of stay hours on all pre-onset test hours, seed 0.](figures/figS_auroc_by_stay.png){width=6.3in}

# S4. New-site calibration for all models and methods

Table S3 extends Table 5 of the main text to the FedAvg BiLSTM and to the ensemble with default XGBoost settings. The ranking of the methods is the same for all three models. The ensemble with tuned XGBoost had the lowest alarm burden of the three under every method that meets the bound.

: Table S3. New-site calibration, all models (below-target rate as mean ± 95% CI half-width over three seeds).

| Target (%) | Model | Method | k | Below target (%) | Mean sens. | Worst site | NSA (%) | Episodes per day |
|-----|----------------|----------------|-----|-----------|-------|-------|------|-------|
| 80 | FedAvg BiLSTM | Naive federated | 0 | 42.5 ± 8.1 | 0.812 | 0.711 | 63.2 | 0.50 |
| 80 | FedAvg BiLSTM | CDF pooling | 0 | 47.2 ± 12.8 | 0.803 | 0.705 | 61.8 | 0.49 |
| 80 | FedAvg BiLSTM | HCP | 0 | 0.0 ± 0.0 | 0.957 | 0.916 | 89.2 | 0.70 |
| 80 | FedAvg BiLSTM | Repeated subsampling | 0 | 0.0 ± 0.1 | 0.955 | 0.913 | 88.9 | 0.70 |
| 80 | FedAvg BiLSTM | Local only | 10 | 37.1 ± 2.6 | 0.818 | 0.810 | 65.4 | 0.52 |
| 80 | FedAvg BiLSTM | Site-robust (pooled) | 0 | 10.9 ± 9.4 | 0.882 | 0.809 | 74.4 | 0.59 |
| 80 | FedAvg BiLSTM | Proposed zero-shot | 0 | 7.8 ± 8.8 | 0.894 | 0.828 | 76.8 | 0.61 |
| 80 | FedAvg BiLSTM | Site-robust (pooled) + local | 10 | 5.9 ± 4.1 | 0.901 | 0.859 | 78.1 | 0.62 |
| 80 | FedAvg BiLSTM | Proposed few-shot | 10 | 4.3 ± 4.6 | 0.909 | 0.867 | 79.7 | 0.63 |
| 80 | Ensemble, default XGBoost | Naive federated | 0 | 50.1 ± 12.0 | 0.793 | 0.711 | 50.3 | 0.45 |
| 80 | Ensemble, default XGBoost | CDF pooling | 0 | 48.0 ± 14.3 | 0.799 | 0.724 | 51.0 | 0.45 |
| 80 | Ensemble, default XGBoost | HCP | 0 | 0.0 ± 0.1 | 0.954 | 0.926 | 80.5 | 0.69 |
| 80 | Ensemble, default XGBoost | Repeated subsampling | 0 | 0.1 ± 0.1 | 0.953 | 0.924 | 80.3 | 0.69 |
| 80 | Ensemble, default XGBoost | Local only | 10 | 37.0 ± 1.9 | 0.819 | 0.812 | 57.6 | 0.50 |
| 80 | Ensemble, default XGBoost | Site-robust (pooled) | 0 | 13.1 ± 10.8 | 0.869 | 0.806 | 62.2 | 0.55 |
| 80 | Ensemble, default XGBoost | Proposed zero-shot | 0 | 9.8 ± 7.8 | 0.881 | 0.815 | 64.6 | 0.57 |
| 80 | Ensemble, default XGBoost | Site-robust (pooled) + local | 10 | 7.8 ± 5.2 | 0.892 | 0.857 | 67.3 | 0.59 |
| 80 | Ensemble, default XGBoost | Proposed few-shot | 10 | 6.1 ± 3.4 | 0.900 | 0.860 | 68.9 | 0.60 |
| 80 | Proposed ensemble (tuned XGBoost) | Naive federated | 0 | 48.4 ± 22.0 | 0.792 | 0.687 | 53.1 | 0.45 |
| 80 | Proposed ensemble (tuned XGBoost) | CDF pooling | 0 | 46.6 ± 26.6 | 0.796 | 0.687 | 53.3 | 0.45 |
| 80 | Proposed ensemble (tuned XGBoost) | HCP | 0 | 0.0 ± 0.0 | 0.958 | 0.936 | 83.6 | 0.69 |
| 80 | Proposed ensemble (tuned XGBoost) | Repeated subsampling | 0 | 0.0 ± 0.0 | 0.957 | 0.934 | 83.5 | 0.69 |
| 80 | Proposed ensemble (tuned XGBoost) | Local only | 10 | 37.5 ± 2.1 | 0.819 | 0.810 | 59.6 | 0.50 |
| 80 | Proposed ensemble (tuned XGBoost) | Site-robust (pooled) | 0 | 15.3 ± 1.9 | 0.861 | 0.773 | 65.0 | 0.55 |
| 80 | Proposed ensemble (tuned XGBoost) | Proposed zero-shot | 0 | 12.1 ± 2.7 | 0.873 | 0.790 | 67.2 | 0.56 |
| 80 | Proposed ensemble (tuned XGBoost) | Site-robust (pooled) + local | 10 | 7.7 ± 2.3 | 0.889 | 0.849 | 70.3 | 0.59 |
| 80 | Proposed ensemble (tuned XGBoost) | Proposed few-shot | 10 | 6.4 ± 2.0 | 0.896 | 0.856 | 71.7 | 0.60 |
| 90 | FedAvg BiLSTM | Naive federated | 0 | 44.5 ± 6.4 | 0.903 | 0.831 | 77.9 | 0.62 |
| 90 | FedAvg BiLSTM | CDF pooling | 0 | 50.3 ± 10.3 | 0.894 | 0.820 | 76.1 | 0.60 |
| 90 | FedAvg BiLSTM | HCP | 0 | 0.0 ± 0.0 | 1.000 | 1.000 | 100.0 | 0.67 |
| 90 | FedAvg BiLSTM | Repeated subsampling | 0 | 0.0 ± 0.0 | 1.000 | 1.000 | 100.0 | 0.67 |
| 90 | FedAvg BiLSTM | Local only | 10 | 36.2 ± 3.2 | 0.907 | 0.899 | 81.0 | 0.64 |
| 90 | FedAvg BiLSTM | Site-robust (pooled) | 0 | 9.0 ± 14.0 | 0.952 | 0.914 | 88.4 | 0.69 |
| 90 | FedAvg BiLSTM | Proposed zero-shot | 0 | 5.6 ± 10.8 | 0.960 | 0.926 | 90.2 | 0.71 |
| 90 | FedAvg BiLSTM | Site-robust (pooled) + local | 10 | 4.5 ± 5.4 | 0.964 | 0.944 | 91.4 | 0.72 |
| 90 | FedAvg BiLSTM | Proposed few-shot | 10 | 2.8 ± 4.3 | 0.968 | 0.949 | 92.4 | 0.72 |
| 90 | Ensemble, default XGBoost | Naive federated | 0 | 53.4 ± 8.5 | 0.886 | 0.829 | 65.7 | 0.58 |
| 90 | Ensemble, default XGBoost | CDF pooling | 0 | 51.2 ± 6.9 | 0.890 | 0.833 | 66.4 | 0.58 |
| 90 | Ensemble, default XGBoost | HCP | 0 | 0.0 ± 0.0 | 1.000 | 1.000 | 100.0 | 0.67 |
| 90 | Ensemble, default XGBoost | Repeated subsampling | 0 | 0.0 ± 0.0 | 1.000 | 1.000 | 100.0 | 0.67 |
| 90 | Ensemble, default XGBoost | Local only | 10 | 34.5 ± 3.4 | 0.909 | 0.903 | 73.1 | 0.63 |
| 90 | Ensemble, default XGBoost | Site-robust (pooled) | 0 | 19.9 ± 12.3 | 0.935 | 0.889 | 76.0 | 0.66 |
| 90 | Ensemble, default XGBoost | Proposed zero-shot | 0 | 14.2 ± 11.1 | 0.945 | 0.902 | 78.5 | 0.67 |
| 90 | Ensemble, default XGBoost | Site-robust (pooled) + local | 10 | 9.9 ± 6.6 | 0.955 | 0.936 | 81.3 | 0.69 |
| 90 | Ensemble, default XGBoost | Proposed few-shot | 10 | 7.4 ± 6.6 | 0.960 | 0.940 | 82.7 | 0.70 |
| 90 | Proposed ensemble (tuned XGBoost) | Naive federated | 0 | 51.9 ± 29.1 | 0.894 | 0.849 | 71.3 | 0.60 |
| 90 | Proposed ensemble (tuned XGBoost) | CDF pooling | 0 | 52.3 ± 31.3 | 0.892 | 0.842 | 71.1 | 0.59 |
| 90 | Proposed ensemble (tuned XGBoost) | HCP | 0 | 0.0 ± 0.0 | 1.000 | 1.000 | 100.0 | 0.67 |
| 90 | Proposed ensemble (tuned XGBoost) | Repeated subsampling | 0 | 0.0 ± 0.0 | 1.000 | 1.000 | 100.0 | 0.67 |
| 90 | Proposed ensemble (tuned XGBoost) | Local only | 10 | 35.8 ± 3.8 | 0.907 | 0.900 | 75.4 | 0.62 |
| 90 | Proposed ensemble (tuned XGBoost) | Site-robust (pooled) | 0 | 13.8 ± 7.0 | 0.943 | 0.909 | 80.6 | 0.67 |
| 90 | Proposed ensemble (tuned XGBoost) | Proposed zero-shot | 0 | 9.7 ± 7.5 | 0.952 | 0.922 | 82.4 | 0.68 |
| 90 | Proposed ensemble (tuned XGBoost) | Site-robust (pooled) + local | 10 | 7.2 ± 3.0 | 0.958 | 0.943 | 84.5 | 0.70 |
| 90 | Proposed ensemble (tuned XGBoost) | Proposed few-shot | 10 | 5.2 ± 3.9 | 0.963 | 0.949 | 85.6 | 0.70 |

Figure S5 summarises the calibration steps and the evaluation protocol. Figure S6 shows how the few-shot rules change with the number k of labelled septic patients at the new site. More local patients do not help a purely local threshold, and the naive threshold combined with local patients stays above the bound, while the proposed few-shot threshold stays well under it.

![Figure S5. Site-robust calibration from score histograms. The server checks each level by leaving each source out, keeps the largest level every source passes, and deploys the lowest leave-one-source-out threshold; a new site may lower it further with its own labelled patients.](figures/figS_calibration_flow.png){width=6.3in}

![Figure S6. Only the proposed few-shot threshold stays under the Theorem 1 bound for every number of local labels. New-site below-target rate against the number of labelled septic patients k (proposed ensemble, mean of three seeds); k = 0 is the zero-shot threshold.](figures/figS_fewshot.png){width=6.3in}

# S5. Sensitivity and alarm burden at each left-out site

Table S4 gives the mean sensitivity at each left-out site for the proposed ensemble, the numbers behind Figure 4, for both targets.

: Table S4. Mean sensitivity by left-out site (proposed ensemble).

| Target (%) | Method | A-MICU | A-SICU | A-unknown | B-MICU | B-SICU | B-unknown |
|-------|----------------|--------|--------|--------|--------|--------|--------|
| 80 | Naive federated | 0.829 | 0.819 | 0.774 | 0.770 | 0.876 | 0.687 |
| 80 | HCP | 0.962 | 0.938 | 0.958 | 0.972 | 0.972 | 0.944 |
| 80 | Local only | 0.819 | 0.823 | 0.814 | 0.818 | 0.817 | 0.820 |
| 80 | Site-robust (pooled) | 0.879 | 0.858 | 0.869 | 0.875 | 0.913 | 0.773 |
| 80 | Proposed zero-shot | 0.889 | 0.865 | 0.887 | 0.888 | 0.921 | 0.790 |
| 80 | Proposed few-shot | 0.902 | 0.884 | 0.905 | 0.903 | 0.926 | 0.856 |
| 90 | Naive federated | 0.905 | 0.886 | 0.893 | 0.899 | 0.929 | 0.851 |
| 90 | HCP | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 90 | Local only | 0.912 | 0.906 | 0.903 | 0.909 | 0.905 | 0.908 |
| 90 | Site-robust (pooled) | 0.955 | 0.924 | 0.946 | 0.958 | 0.961 | 0.912 |
| 90 | Proposed zero-shot | 0.963 | 0.938 | 0.955 | 0.965 | 0.966 | 0.923 |
| 90 | Proposed few-shot | 0.970 | 0.954 | 0.965 | 0.971 | 0.971 | 0.949 |

Figure S7 shows the matching alarm burden. The proposed thresholds alert fewer non-septic patients than HCP at every site; B-unknown, the site where the naive threshold fails most, has the lowest burden for all methods.

![Figure S7. The proposed thresholds alert fewer non-septic patients than HCP at every left-out site. Share of non-septic patients alerted at the 80% target (proposed ensemble, mean of three seeds).](figures/figS_site_alarm.png){width=6.3in}

# S6. Subgroup results

Table S5 reports the hospital-level ensemble with one threshold per hospital, set in-sample to give 80% patient-level sensitivity across all of that hospital's test patients. Small groups (for example 29 septic patients in A-SICU) have wide uncertainty. Figure S8 shows the same results graphically.

: Table S5. Hospital-level subgroup results at each hospital's 80% threshold (test patients, three seeds).

| Hospital | Dimension | Group | Patients | Septic | AUROC | Sensitivity | NSA (%) |
|------|--------|--------|-------|------|-------|--------|------|
| A | Age | 50-64 | 1155 | 86 | 0.835 | 0.826 | 39.7 |
| A | Age | 65-79 | 1395 | 90 | 0.789 | 0.781 | 41.4 |
| A | Age | 80+ | 564 | 39 | 0.785 | 0.761 | 42.5 |
| A | Age | <50 | 858 | 47 | 0.832 | 0.830 | 45.7 |
| A | Sex | female | 1619 | 103 | 0.814 | 0.835 | 41.2 |
| A | Sex | male | 2353 | 159 | 0.807 | 0.780 | 42.5 |
| A | ICU unit | MICU | 1066 | 100 | 0.772 | 0.853 | 55.5 |
| A | ICU unit | SICU | 1048 | 29 | 0.838 | 0.540 | 18.5 |
| A | ICU unit | unknown | 1858 | 133 | 0.798 | 0.820 | 48.3 |
| B | Age | 50-64 | 1187 | 54 | 0.820 | 0.864 | 39.6 |
| B | Age | 65-79 | 1311 | 55 | 0.783 | 0.745 | 43.9 |
| B | Age | 80+ | 457 | 21 | 0.807 | 0.825 | 44.0 |
| B | Age | <50 | 985 | 38 | 0.840 | 0.789 | 37.8 |
| B | Sex | female | 1814 | 70 | 0.802 | 0.762 | 38.9 |
| B | Sex | male | 2126 | 98 | 0.817 | 0.833 | 42.9 |
| B | ICU unit | MICU | 1362 | 64 | 0.823 | 0.839 | 49.9 |
| B | ICU unit | SICU | 1352 | 57 | 0.762 | 0.784 | 44.6 |
| B | ICU unit | unknown | 1226 | 47 | 0.852 | 0.780 | 27.5 |

Table S6 gives the numbers behind Figure 5 of the main text.

: Table S6. New-site sensitivity by subgroup (six left-out sites, 100 repetitions, mean of three seeds).

| Target (%) | Dimension | Group | Naive federated | Proposed zero-shot | Proposed few-shot |
|------|--------|--------|---------|---------|---------|
| 80 | Age | 50-64 | 0.817 | 0.896 | 0.915 |
| 80 | Age | 65-79 | 0.766 | 0.854 | 0.878 |
| 80 | Age | 80+ | 0.787 | 0.879 | 0.902 |
| 80 | Age | <50 | 0.798 | 0.894 | 0.910 |
| 80 | Sex | female | 0.772 | 0.855 | 0.877 |
| 80 | Sex | male | 0.804 | 0.894 | 0.914 |
| 80 | ICU unit | MICU | 0.804 | 0.890 | 0.903 |
| 80 | ICU unit | SICU | 0.851 | 0.899 | 0.910 |
| 80 | ICU unit | unknown | 0.751 | 0.860 | 0.892 |
| 90 | Age | 50-64 | 0.915 | 0.964 | 0.972 |
| 90 | Age | 65-79 | 0.871 | 0.945 | 0.958 |
| 90 | Age | 80+ | 0.896 | 0.953 | 0.963 |
| 90 | Age | <50 | 0.908 | 0.957 | 0.966 |
| 90 | Sex | female | 0.873 | 0.941 | 0.953 |
| 90 | Sex | male | 0.911 | 0.962 | 0.973 |
| 90 | ICU unit | MICU | 0.903 | 0.965 | 0.972 |
| 90 | ICU unit | SICU | 0.912 | 0.953 | 0.963 |
| 90 | ICU unit | unknown | 0.882 | 0.945 | 0.960 |

![Figure S8. Hospital-level subgroup results: hourly AUROC and patient sensitivity at each hospital's 80% threshold.](figures/figS3_subgroup_hospital.png){width=6.3in}

# S7. Explainability details

Table S7 splits each model's attribution by input type. Measurement-process inputs (time since last measurement and measured flags) carry a large share for both models. Figure S9 shows how the BiLSTM's attribution is spread over the 48-hour window, and Figure S10 shows the TreeSHAP summary for the federated XGBoost model.

: Table S7. Share of absolute attribution by input type (three seeds).

| Input type | BiLSTM (%) | XGBoost (%) |
|--------------------|----------|----------|
| demographic/admission | 7.6 | 12.1 |
| measured flag | 13.3 | 1.3 |
| time since measured | 44.8 | 27.5 |
| trend | 0.0 | 36.2 |
| value | 34.3 | 22.9 |

![Figure S9. BiLSTM integrated-gradient attribution by hour before the prediction (seed mean).](figures/figS1_bilstm_lag.png){width=4.8in}

![Figure S10. TreeSHAP summary of the federated XGBoost model (seed 0, 2,000 test hours).](figures/figS2_xgb_beeswarm.png){width=5.2in}

# S8. FedWeight reimplementation

FedWeight [Zhu et al., npj Digital Medicine 2025] was reimplemented from the published description, since the original was built for eICU with medication features. Choices left open by the paper or adapted here: one weight per patient from the mean of the 108 standardised inputs over the stay; a variational autoencoder with 64 hidden and 16 latent units trained for 200 epochs per site; lambda = 1; log density ratios centred at the site median and clipped to [-3, 3]; weights scaled to mean 1 per site; and model selection by importance-weighted source validation AUPRC, because the zero-shot setting has no labels at the new site. The effective sample size stayed at about 45% of each source site. Table S8 gives the AUROC at each left-out site and Figure S11 shows it with the spread over seeds.

: Table S8. Hourly AUROC at each left-out site (mean of three seeds).

| Left-out site | FedAvg BiLSTM | FedWeight BiLSTM | Proposed ensemble |
|----------|------------|------------|------------|
| A-MICU | 0.761 | 0.752 | 0.753 |
| A-SICU | 0.807 | 0.764 | 0.811 |
| A-unknown | 0.725 | 0.686 | 0.749 |
| B-MICU | 0.739 | 0.738 | 0.797 |
| B-SICU | 0.647 | 0.654 | 0.721 |
| B-unknown | 0.805 | 0.809 | 0.840 |

![Figure S11. FedWeight does not raise new-site discrimination above FedAvg at most sites, while the proposed ensemble is highest at five of six. Hourly AUROC at each left-out site (mean ± SD over three seeds).](figures/figS_fedweight_sites.png){width=6.3in}

# S9. Verification of the hierarchical baselines

The histogram implementations of HCP and CDF pooling were compared with exact implementations of the weighted quantile in Lee, Barber and Willett (arXiv:2306.06342, Equation 6 and Proposition 1) on 2,000 random federations (2 to 11 sites of 5 to 119 patients with beta-distributed scores) at four levels, 16,000 comparisons in total. After the tie rule was aligned with the paper's quantile definition, no comparison differed by more than one histogram bin, and every difference made the histogram threshold lower, that is, more cautious. Repeated subsampling follows the p-value-averaging form in Section 2.3.4 of the same paper, which equals HCP applied to the drawn scores.

# S10. Simulation design for Theorem 1

Each simulated federation had m + 1 sites. Every site drew its own beta distribution of warning scores, with both parameters uniform on [0.5, 6], and between 15 and 79 septic patients. The first m sites acted as sources and the last as the new site. A site failed when the share of its septic patients scoring at or above the threshold fell below the target. Table S9 extends Table 7 of the main text with the mean threshold of each method, a proxy for alarm burden (a lower threshold alerts more patients). Figure S12 plots the failure rates against the number of sources.

: Table S9. Simulation results (1,500 federations per row).

| m | Target (%) | Bound | Fail, site-robust (pooled) | Fail, proposed | Fail, HCP | Mean threshold, site-robust | Mean threshold, proposed | Mean threshold, HCP |
|------|------|------|---------|--------|-------|---------|---------|--------|
| 3 | 90 | 0.250 | 0.163 | 0.109 | 0.000 | 0.084 | 0.055 | 0.000 |
| 3 | 80 | 0.250 | 0.167 | 0.130 | 0.000 | 0.121 | 0.094 | 0.000 |
| 5 | 90 | 0.167 | 0.103 | 0.083 | 0.000 | 0.048 | 0.038 | 0.000 |
| 5 | 80 | 0.167 | 0.091 | 0.078 | 0.123 | 0.079 | 0.066 | 0.097 |
| 10 | 90 | 0.091 | 0.057 | 0.047 | 0.082 | 0.021 | 0.018 | 0.028 |
| 10 | 80 | 0.091 | 0.052 | 0.046 | 0.236 | 0.042 | 0.037 | 0.175 |

![Figure S12. The proposed threshold stays under the bound 1/(m+1) for every number of sources, while HCP exceeds it at m = 10 for the 80% target and the naive threshold exceeds it everywhere. Simulated share of new sites below target (1,500 federations per point).](figures/figS_simulation.png){width=6.3in}
