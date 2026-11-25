"""Write paper/supplement.md from saved results (tables are generated, not typed by hand).

Then build it with: python scripts/build_docx.py paper/supplement.md paper/J1_supplement.docx --no-eqnum
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.cinc2019 import CLIP, DYNAMIC, VITALS  # noqa: E402
from src.data.sites import SITES  # noqa: E402

R, T = ROOT / "results", ROOT / "paper" / "tables"
NAMES = {"fed_naive": "Naive federated", "hier_pool": "CDF pooling", "hier_hcp": "HCP",
         "hier_subsample": "Repeated subsampling", "local_k": "Local only", "local_full": "Local, all calibration patients",
         "min_naive_k": "Naive + local", "fed_robust": "Site-robust (pooled)", "fed_robust_l2o": "Proposed zero-shot",
         "min_robust_k": "Site-robust (pooled) + local", "min_l2o_k": "Proposed few-shot", "min_pool_k": "CDF pooling + local"}
MODEL = {"BiLSTM": "FedAvg BiLSTM", "BiLSTM+XGB": "Ensemble, default XGBoost", "BiLSTM+XGB tuned": "Proposed ensemble (tuned XGBoost)"}


def md_table(df: pd.DataFrame, widths: list[int]) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("-" * w for w in widths) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def pct(x):
    return f"{100 * x:.1f}"


def main() -> None:
    out = []
    w = out.append
    w("---\ntitle: \"Supplementary material: Federated sepsis early warning with a site-level sensitivity guarantee for hospitals that join later\"\n---\n")
    w("This supplement gives the input variables, additional results and checks that support the main text. "
      "Tables and figures are numbered S1, S2 and so on. All values are means over three seeds unless stated otherwise.\n")

    # S1 variables
    w("# S1. Input variables\n")
    w("Table S1 lists the 34 time-varying variables and the plausible ranges used for clipping. Each variable gives "
      "three model inputs (carried-forward value, measured flag, hours since last measurement). Static inputs are age, "
      "sex, MICU flag, SICU flag, unknown-unit flag and hours from hospital to ICU admission.\n")
    v = pd.DataFrame({"Variable": DYNAMIC, "Type": ["Vital sign" if d in VITALS else "Laboratory" for d in DYNAMIC],
                      "Clipping range": [f"{CLIP[d][0]} to {CLIP[d][1]}" for d in DYNAMIC]})
    w(": Table S1. Time-varying input variables.\n")
    w(md_table(v, [20, 14, 20]) + "\n")
    w("Figure S1 shows how the training target, the patient-level warning window and the evaluation window are placed around the onset of one septic patient.\n")
    w("![Figure S1. Labelling and evaluation windows for one septic patient. The challenge label turns positive 6 h before onset; the model is trained to flag these hours, the warning score of the patient is the highest two-hour alert score in the 48 h before onset, and hours at or after onset or after 72 h of stay are not evaluated.](figures/figS_label_timeline.png){width=6.3in}\n")

    # S2 tuning
    w("# S2. Federated XGBoost tuning\n")
    tu = pd.read_csv(R / "fedxgb_tuning.csv")
    w(f"A random search over {len(tu)} configurations was run with hospital clients. Selection used federated validation "
      "AUPRC on a fixed 10% of each client's training patients; test AUROC is shown only for information. "
      "The search space was depth {3, 4, 6, 8}, minimum child weight {5, 20, 50, 100}, lambda {1, 5, 20}, subsample "
      "{0.6, 0.8, 1.0}, column sample {0.4, 0.6, 0.8}, learning rate {0.05, 0.1, 0.2}, trees per client per round "
      "{5, 10, 20} and negatives per positive {5, 10, 30}. Table S2 lists the ten best configurations. "
      f"The correlation between validation AUPRC and test AUROC was {tu[['val_auprc', 'test_auroc_A']].corr().iloc[0, 1]:.2f} "
      f"at hospital A and {tu[['val_auprc', 'test_auroc_B']].corr().iloc[0, 1]:.2f} at hospital B, so tuning had little leverage.\n")
    top = tu.sort_values("val_auprc", ascending=False).head(10)
    tt = pd.DataFrame({"Depth": top.depth.values, "MCW": top.mcw.values.astype(int),
                       "Lambda": top.lam.values, "Subs.": top.subsample.values, "Col.": top.colsample.values,
                       "LR": top.eta.values, "Trees": top.k.values, "Neg.": top.neg_ratio.values,
                       "Val. AUPRC": top.val_auprc.map("{:.4f}".format).values,
                       "AUROC A": top.test_auroc_A.map("{:.3f}".format).values,
                       "AUROC B": top.test_auroc_B.map("{:.3f}".format).values})
    w(": Table S2. Ten best federated XGBoost configurations by validation AUPRC, best first (the first was used). "
      "MCW: minimum child weight; Subs.: subsample; Col.: column sample; LR: learning rate; Trees: trees per client per "
      "round; Neg.: negatives per positive; AUROC: test, first 72 h.\n")
    w(md_table(tt, [7, 8, 8, 7, 6, 6, 7, 6, 10, 9, 9]) + "\n")
    w("Figure S2 plots every configuration and shows that validation AUPRC barely ranks configurations by test AUROC.\n")
    w("![Figure S2. Validation AUPRC is a weak guide to test AUROC for federated XGBoost. Each point is one of the 60 configurations; the star marks the selected one.](figures/figS_tuning.png){width=6.3in}\n")

    # S3 hospital-level discrimination (curves)
    w("# S3. Discrimination at the participating hospitals\n")
    w("Figure S3 gives the ROC and precision-recall curves behind Table 4 of the main text for one seed, and Figure S4 splits the hourly AUROC by hour of stay. Precision is low for every model because only about 1% of evaluated hours are positive. Discrimination is highest in the first two days of stay and falls in later hours, which is one reason the evaluation is limited to the first 72 h.\n")
    w("![Figure S3. The proposed ensemble matches or exceeds central training at both hospitals, while each local model loses discrimination at the other hospital. ROC (top) and precision-recall (bottom) curves on test patients, first 72 h, seed 0; AUROC in brackets. Grey lines: chance level and positive rate.](figures/figS_roc_pr.png){width=6.3in}\n")
    w("![Figure S4. Discrimination is highest early in the stay and lowest after 72 h. Hourly AUROC within bands of stay hours on all pre-onset test hours, seed 0.](figures/figS_auroc_by_stay.png){width=6.3in}\n")

    # S3 all conformal
    s = pd.read_csv(R / "conformal_sites_min2_3seeds.csv")
    s["k"] = s["k"].fillna(0).astype(int)
    w("# S4. New-site calibration for all models and methods\n")
    w("Table S3 extends Table 5 of the main text to the FedAvg BiLSTM and to the ensemble with default XGBoost settings. "
      "The ranking of the methods is the same for all three models. The ensemble with tuned XGBoost had the lowest alarm "
      "burden of the three under every method that meets the bound.\n")
    keep = ["fed_naive", "hier_pool", "hier_hcp", "hier_subsample", "local_k", "fed_robust", "fed_robust_l2o",
            "min_robust_k", "min_l2o_k"]
    q = s[s.method.isin(keep) & s.k.isin([0, 10])].copy()
    q["o"] = q.method.map({m: i for i, m in enumerate(keep)})
    q["mo"] = q.model.map({m: i for i, m in enumerate(MODEL)})
    q = q.sort_values(["alpha", "mo", "o"], ascending=[False, True, True])
    t3 = pd.DataFrame({"Target (%)": (100 * (1 - q.alpha)).round().astype(int).astype(str),
                       "Model": q.model.map(MODEL).values, "Method": q.method.map(NAMES).values,
                       "k": q.k.values, "Below target (%)": [f"{pct(a)} ± {pct(b)}" for a, b in zip(q.below_target, q.below_target_ci)],
                       "Mean sens.": q.coverage_mean.map("{:.3f}".format).values,
                       "Worst site": q.worst_site_coverage.map("{:.3f}".format).values,
                       "NSA (%)": q.nonseptic_alarmed.map(pct).values,
                       "Episodes per day": q.episodes_per_patient_day.map("{:.2f}".format).values})
    w(": Table S3. New-site calibration, all models (below-target rate as mean ± 95% CI half-width over three seeds).\n")
    w(md_table(t3, [5, 16, 16, 5, 11, 7, 7, 6, 7]) + "\n")
    w("Figure S5 summarises the calibration steps and the evaluation protocol. Figure S6 shows how the few-shot rules change with the number k of labelled septic patients at the new site. More local patients do not help a purely local threshold, and the naive threshold combined with local patients stays above the bound, while the proposed few-shot threshold stays well under it.\n")
    w("![Figure S5. Site-robust calibration from score histograms. The server checks each level by leaving each source out, keeps the largest level every source passes, and deploys the lowest leave-one-source-out threshold; a new site may lower it further with its own labelled patients.](figures/figS_calibration_flow.png){width=6.3in}\n")
    w("![Figure S6. Only the proposed few-shot threshold stays under the Theorem 1 bound for every number of local labels. New-site below-target rate against the number of labelled septic patients k (proposed ensemble, mean of three seeds); k = 0 is the zero-shot threshold.](figures/figS_fewshot.png){width=6.3in}\n")

    # S4 per site
    g = pd.read_csv(T / "supp_conformal_by_site.csv")
    w("# S5. Sensitivity and alarm burden at each left-out site\n")
    w("Table S4 gives the mean sensitivity at each left-out site for the proposed ensemble, the numbers behind Figure 4, "
      "for both targets.\n")
    rows = []
    for a in (0.2, 0.1):
        for m in ["fed_naive", "hier_hcp", "local_k", "fed_robust", "fed_robust_l2o", "min_l2o_k"]:
            k = 10 if m in ("local_k", "min_l2o_k") else 0
            x = g[(g.alpha == a) & (g.method == m) & (g.k == k)].set_index("new_site").reindex(SITES)
            rows.append([f"{100 * (1 - a):.0f}", NAMES[m]] + [f"{c:.3f}" for c in x["cov"]])
    w(": Table S4. Mean sensitivity by left-out site (proposed ensemble).\n")
    w(md_table(pd.DataFrame(rows, columns=["Target (%)", "Method"] + SITES), [7, 16, 8, 8, 8, 8, 8, 8]) + "\n")
    w("Figure S7 shows the matching alarm burden. The proposed thresholds alert fewer non-septic patients than HCP at every site; B-unknown, the site where the naive threshold fails most, has the lowest burden for all methods.\n")
    w("![Figure S7. The proposed thresholds alert fewer non-septic patients than HCP at every left-out site. Share of non-septic patients alerted at the 80% target (proposed ensemble, mean of three seeds).](figures/figS_site_alarm.png){width=6.3in}\n")

    # S5 subgroups
    w("# S6. Subgroup results\n")
    a_ = pd.read_csv(R / "subgroups_hospital.csv")
    sa = a_.groupby(["hospital", "dim", "group"]).agg(n=("n_patients", "first"), ns=("n_septic", "first"),
                                                     au=("auroc", "mean"), se=("sensitivity_at_80", "mean"),
                                                     nsa=("nonseptic_alarmed_at_80", "mean")).reset_index()
    sa = sa[sa.dim != "hospital_grp"]
    w("Table S5 reports the hospital-level ensemble with one threshold per hospital, set in-sample to give 80% patient-level "
      "sensitivity across all of that hospital's test patients. Small groups (for example 29 septic patients in A-SICU) have "
      "wide uncertainty. Figure S8 shows the same results graphically.\n")
    t5 = pd.DataFrame({"Hospital": sa.hospital, "Dimension": sa.dim.map({"age": "Age", "sex": "Sex", "unit": "ICU unit"}),
                       "Group": sa.group, "Patients": sa.n, "Septic": sa.ns, "AUROC": sa.au.map("{:.3f}".format),
                       "Sensitivity": sa.se.map("{:.3f}".format), "NSA (%)": sa.nsa.map(pct)})
    w(": Table S5. Hospital-level subgroup results at each hospital's 80% threshold (test patients, three seeds).\n")
    w(md_table(t5, [6, 8, 8, 7, 6, 7, 8, 6]) + "\n")
    b = pd.read_csv(R / "subgroups_conformal.csv")
    b = b[b.method.isin(["fed_naive", "fed_robust_l2o", "min_l2o_k10"]) & (b.dim != "hospital_grp")]
    sb = b.groupby(["alpha", "method", "dim", "group"]).agg(cov=("coverage", "mean"), sd=("coverage", "std"),
                                                            nsa=("nonseptic_alarmed", "mean")).reset_index()
    rows = []
    for (a, dim, grp), x in sb.groupby(["alpha", "dim", "group"]):
        x = x.set_index("method")
        rows.append([f"{100 * (1 - a):.0f}", {"age": "Age", "sex": "Sex", "unit": "ICU unit"}[dim], grp]
                    + [f"{x.loc[m, 'cov']:.3f}" for m in ["fed_naive", "fed_robust_l2o", "min_l2o_k10"]])
    t6 = pd.DataFrame(rows, columns=["Target (%)", "Dimension", "Group", "Naive federated", "Proposed zero-shot", "Proposed few-shot"])
    t6 = t6.sort_values("Target (%)", ascending=True, kind="stable")
    w("Table S6 gives the numbers behind Figure 5 of the main text.\n")
    w(": Table S6. New-site sensitivity by subgroup (six left-out sites, 100 repetitions, mean of three seeds).\n")
    w(md_table(t6, [6, 8, 8, 9, 9, 9]) + "\n")
    w("![Figure S8. Hospital-level subgroup results: hourly AUROC and patient sensitivity at each hospital's 80% threshold.](figures/figS3_subgroup_hospital.png){width=6.3in}\n")

    # S6 explainability
    ty = pd.read_csv(R / "shap_types.csv")
    tyy = ty.groupby(["model", "type"])["share"].mean().unstack(0).fillna(0)
    w("# S7. Explainability details\n")
    w("Table S7 splits each model's attribution by input type. Measurement-process inputs (time since last measurement and "
      "measured flags) carry a large share for both models. Figure S9 shows how the BiLSTM's attribution is spread over the "
      "48-hour window, and Figure S10 shows the TreeSHAP summary for the federated XGBoost model.\n")
    t7 = pd.DataFrame({"Input type": tyy.index, "BiLSTM (%)": (100 * tyy["BiLSTM"]).map("{:.1f}".format).values,
                       "XGBoost (%)": (100 * tyy["XGBoost"]).map("{:.1f}".format).values})
    w(": Table S7. Share of absolute attribution by input type (three seeds).\n")
    w(md_table(t7, [20, 10, 10]) + "\n")
    w("![Figure S9. BiLSTM integrated-gradient attribution by hour before the prediction (seed mean).](figures/figS1_bilstm_lag.png){width=4.8in}\n")
    w("![Figure S10. TreeSHAP summary of the federated XGBoost model (seed 0, 2,000 test hours).](figures/figS2_xgb_beeswarm.png){width=5.2in}\n")

    # S7 FedWeight
    fw = pd.read_csv(R / "fedweight_new_site_auroc.csv")
    piv = fw.groupby(["new_site", "model"]).auroc.mean().unstack()
    w("# S8. FedWeight reimplementation\n")
    w("FedWeight [Zhu et al., npj Digital Medicine 2025] was reimplemented from the published description, since the original "
      "was built for eICU with medication features. Choices left open by the paper or adapted here: one weight per patient from "
      "the mean of the 108 standardised inputs over the stay; a variational autoencoder with 64 hidden and 16 latent units "
      "trained for 200 epochs per site; lambda = 1; log density ratios centred at the site median and clipped to [-3, 3]; "
      "weights scaled to mean 1 per site; and model selection by importance-weighted source validation AUPRC, because the "
      "zero-shot setting has no labels at the new site. The effective sample size stayed at about 45% of each source site. "
      "Table S8 gives the AUROC at each left-out site and Figure S11 shows it with the spread over seeds.\n")
    t8 = piv.reindex(SITES).reset_index()
    for c in t8.columns[1:]:
        t8[c] = t8[c].map("{:.3f}".format)
    t8 = t8.rename(columns={"new_site": "Left-out site", "J1 ensemble": "Proposed ensemble"})
    w(": Table S8. Hourly AUROC at each left-out site (mean of three seeds).\n")
    w(md_table(t8, [10, 12, 12, 12]) + "\n")
    w("![Figure S11. FedWeight does not raise new-site discrimination above FedAvg at most sites, while the proposed ensemble is highest at five of six. Hourly AUROC at each left-out site (mean ± SD over three seeds).](figures/figS_fedweight_sites.png){width=6.3in}\n")

    # S8 verification
    w("# S9. Verification of the hierarchical baselines\n")
    w("The histogram implementations of HCP and CDF pooling were compared with exact implementations of the weighted quantile "
      "in Lee, Barber and Willett (arXiv:2306.06342, Equation 6 and Proposition 1) on 2,000 random federations "
      "(2 to 11 sites of 5 to 119 patients with beta-distributed scores) at four levels, 16,000 comparisons in total. "
      "After the tie rule was aligned with the paper's quantile definition, no comparison differed by more than one "
      "histogram bin, and every difference made the histogram threshold lower, that is, more cautious. Repeated subsampling "
      "follows the p-value-averaging form in Section 2.3.4 of the same paper, which equals HCP applied to the drawn scores.\n")

    # S9 simulation
    sim = pd.read_csv(R / "site_guarantee_sim.csv")
    w("# S10. Simulation design for Theorem 1\n")
    w("Each simulated federation had m + 1 sites. Every site drew its own beta distribution of warning scores, with both "
      "parameters uniform on [0.5, 6], and between 15 and 79 septic patients. The first m sites acted as sources and the last as "
      "the new site. A site failed when the share of its septic patients scoring at or above the threshold fell below the "
      "target. Table S9 extends Table 7 of the main text with the mean threshold of each method, a proxy for alarm burden "
      "(a lower threshold alerts more patients). Figure S12 plots the failure rates against the number of sources.\n")
    t9 = pd.DataFrame({"m": sim.m, "Target (%)": (100 * (1 - sim.alpha)).round().astype(int).astype(str),
                       "Bound": sim.bound.map("{:.3f}".format), "Fail, site-robust (pooled)": sim.fail_robust.map("{:.3f}".format),
                       "Fail, proposed": sim.fail_l2o.map("{:.3f}".format), "Fail, HCP": sim.fail_hcp.map("{:.3f}".format),
                       "Mean threshold, site-robust": sim.mean_t_robust.map("{:.3f}".format),
                       "Mean threshold, proposed": sim.mean_t_l2o.map("{:.3f}".format),
                       "Mean threshold, HCP": sim.mean_t_hcp.map("{:.3f}".format)})
    w(": Table S9. Simulation results (1,500 federations per row).\n")
    w(md_table(t9, [6, 6, 6, 9, 8, 7, 9, 9, 8]) + "\n")
    w("![Figure S12. The proposed threshold stays under the bound 1/(m+1) for every number of sources, while HCP exceeds it at m = 10 for the 80% target and the naive threshold exceeds it everywhere. Simulated share of new sites below target (1,500 federations per point).](figures/figS_simulation.png){width=6.3in}\n")
    (ROOT / "paper" / "supplement.md").write_text("\n".join(out), encoding="utf8")
    print("supplement.md written")


if __name__ == "__main__":
    main()
