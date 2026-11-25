---
title: "Federated sepsis early warning with a site-level sensitivity guarantee for hospitals that join later"
---

**Authors:** [Author names, affiliations and corresponding author to be added]

**Abstract.** Federated learning allows hospitals to train a shared sepsis early-warning model without exchanging patient records, yet the alert threshold is still calibrated on the hospitals already in the federation. This study examines whether the promised sensitivity survives at a hospital that joins later and proposes a calibration that preserves it. The PhysioNet/Computing in Cardiology 2019 data (40,336 intensive care stays, two hospitals) were divided into six sites by hospital and ICU unit. Sites trained a bidirectional LSTM and a federated XGBoost model and shared only histograms of patient-level alert scores. The proposed site-robust conformal threshold selects the largest calibration level at which every source site meets the target when left out, then deploys the lowest leave-one-source-out threshold. A proof shows that a new site meets the target sensitivity with probability at least 1 − 1/(m+1) for m exchangeable source sites, and a few-shot rule adds the first labelled patients of the new site. Under leave-one-site-out evaluation over three seeds, the standard federated threshold left the new site below an 80% sensitivity target in 48% of evaluations. The proposed threshold reduced this to 12% (bound 16.7%) and to 6% with ten local septic patients, while alerting on 67% of non-septic patients against 84% for hierarchical conformal prediction. Reweighting the training data toward the new site (FedWeight) did not repair the threshold. The guarantee held across sex, age and ICU-unit subgroups.

**Keywords:** sepsis; early warning; federated learning; conformal prediction; differential privacy; distribution shift

# 1. Introduction

Sepsis is a life-threatening organ dysfunction caused by a dysregulated host response to infection [@singer2016]. Treatment works best when it starts early, which is why intensive care units have long looked for ways to recognise sepsis before it becomes obvious at the bedside. Machine learning models trained on routine vital signs and laboratory values can now predict sepsis onset hours ahead on retrospective data, with reported AUROC values that range from 0.68 to 0.99 in the ICU [@fleuren2020; @moor2021]. An early, interpretable example predicted onset 4 to 12 h in advance with an AUROC of 0.83 to 0.85 [@nemati2018].

Those numbers rarely survive a move to another hospital. When the widely deployed Epic Sepsis Model was validated externally, its AUROC fell to 0.63; it missed 67% of septic patients while alerting on 18% of all hospitalised patients [@wong2021]. Case mix, documentation and testing habits differ between hospitals, and a model or threshold tuned in one place carries those habits with it. Training on data from many hospitals is the obvious remedy, but privacy rules and governance make pooling patient records difficult.

Federated learning offers a way around pooling. Each hospital trains on its own data and shares only model parameters with a server [@mcmahan2017]. Federated sepsis models have performed better than models trained at a single site [@rajendran2023] and have been extended with site-adaptive architectures [@pan2024adaptive], reweighting toward a target hospital [@zhu2025fedweight], edge deployment [@alam2023fedsepsis] and attention-based sequence models [@dusing2025; @chang2026]. These studies report discrimination. None of them states what sensitivity a hospital will actually get when it switches the alert on.

That question is answered by the alert threshold. Conformal prediction can set a threshold with a distribution-free guarantee, for example that at least 80% of septic patients receive a timely alert [@vovk2005; @angelopoulos2023]. Clinical sepsis work has used conformal methods to abstain on unfamiliar patients [@shashikumar2021composer] and to cut false alarms [@dalal2025], and federated versions compute the threshold from statistics that sites share [@lu2023fcp; @humbert2023]. The guarantee, however, covers patients who resemble the calibration patients. A hospital that joins the federation later is exactly the case it does not cover. Hierarchical conformal methods do address a new group [@dunn2023; @lee2023hcp], but their guarantee is averaged over patients and sites, and with the few sites of a typical clinical federation they either fall short or must alert on every patient.

This study proposes a federated sepsis early-warning system whose alert threshold carries a guarantee for the hospital that joins later. The main contributions are the following.

1. A patient-level formulation of the early-warning target at a new site: the share of the site's septic patients alerted within 48 h before onset must reach a promised level, with no or few labels from that site.

2. A site-robust federated conformal threshold computed from score histograms only, with a few-shot rule that adds a new site's first labelled patients without losing either guarantee.

3. A proof that the new site meets the target with probability at least 1 − 1/(m+1) for m exchangeable source sites, a site-level statement that hierarchical conformal prediction does not provide.

4. A leave-one-site-out evaluation on six sites of a public ICU database, covering patient-level differential privacy, alarm burden, subgroups and explainability, against centralised, local, FedAvg, FedProx, federated XGBoost, FedWeight and three hierarchical conformal baselines.

Section 2 reviews related work. Section 3 describes the proposed methodology, Section 4 reports and discusses the results, and Section 5 concludes.

# 2. Related works

## 2.1 Machine learning for sepsis prediction

Most sepsis prediction models are trained and tested within one health system. The Artificial Intelligence Sepsis Expert combined 65 hourly features in an interpretable model and reached an AUROC of 0.83 to 0.85 for horizons of 4 to 12 h, with similar performance on an external public cohort [@nemati2018]. The PhysioNet/Computing in Cardiology Challenge 2019 released hourly data from two hospital systems, kept a third hidden for testing, and scored entries with a utility function that rewards early and penalises late or false alerts [@reyna2020]. Two systematic reviews collected this literature. Fleuren et al. found AUROC values of 0.68 to 0.99 in the ICU across 130 models, but noted that varying sepsis definitions prevented pooling and that only three papers had implemented a model clinically [@fleuren2020]. Moor et al. reached a similar conclusion for 22 ICU studies and found that only two shared code and data [@moor2021].

Reported accuracy often falls in deployment. The Epic Sepsis Model reached an AUROC of only 0.63 at an external academic health system and generated alerts for 18% of hospitalised patients while missing two thirds of septic ones [@wong2021]. COMPOSER responded to this problem with a conformal test for unfamiliar inputs: the model labels such cases indeterminate instead of predicting, and it kept an AUROC of 0.925 to 0.953 across ICU cohorts from two health systems [@shashikumar2021composer]. Dalal et al. combined a time-series deep learning model with conformal prediction for mostly non-ICU patients, reported AUROC values of 0.96 to 0.99 and a 57% reduction in false alarms on external eICU data [@dalal2025]. Both studies use conformal methods to reduce false alarms on a centrally trained model; neither promises a sensitivity level at a new hospital.

## 2.2 Federated learning for sepsis and ICU risk

Federated averaging trains a shared model by averaging locally updated weights [@mcmahan2017], and FedProx adds a proximal term that stabilises training when sites differ [@li2020fedprox]. Rajendran et al. compared local, pooled and federated models for sepsis and acute kidney injury across hospitals and found that federated models outperformed local ones; differences in demographics, medication use and site information drove the heterogeneity [@rajendran2023]. Pan et al. separated inputs into stable and site-specific parts, kept a site-specific sub-model at each hospital, and reached a macro AUROC of 0.783 for sepsis onset across seven eICU hospitals, ahead of multi-task and personalised baselines [@pan2024adaptive]. FedWeight reweights source patients by a density ratio toward a target hospital and outperformed FedAvg and FedProx for sepsis diagnosis and other ICU outcomes on eICU and MIMIC-III [@zhu2025fedweight].

Other work targets the model architecture or the deployment platform. FedSepsis combined structured data and clinical notes in a federated multimodal model on Raspberry Pi and Jetson Nano devices and reported an AUROC of 0.9935 [@alam2023fedsepsis]. Düsing and Cimiano trained a federated attention-enhanced LSTM that handles variable prediction horizons and reported performance approaching a centralised model [@dusing2025]. Chang et al. added a medical knowledge graph, a temporal transformer and meta-learning, and reported an AUC of 0.956 on MIMIC-IV and eICU [@chang2026]. None of these federated studies quantifies uncertainty, applies differential privacy or sets an alert threshold with a stated guarantee.

## 2.3 Conformal calibration across sites

Split conformal prediction turns any score into a prediction set with finite-sample coverage, provided that test and calibration points are exchangeable [@vovk2005; @angelopoulos2023]. Lu et al. extended it to federated clients under partial exchangeability [@lu2023fcp], and Humbert et al. computed the conformal quantile in a single round of communication [@humbert2023]. Both guarantee coverage for clients already in the federation. For a new group, Dunn et al. proposed pooling the group-wise distribution functions and repeated subsampling of one point per group [@dunn2023], and Lee, Barber and Willett introduced hierarchical conformal prediction (HCP) with exact finite-sample coverage [@lee2023hcp]. These guarantees hold for a random patient from a random new group. They do not say how likely a particular new hospital is to reach its target sensitivity. With few groups they also become trivial at strict targets, since HCP must alert on every patient once α(m+1) < 1.

## 2.4 Comparison and research gap

Table 1 compares representative studies by method, data, reported accuracy and main strengths and weaknesses.

: Table 1. Comparison of related studies.

| Ref. | Methodology | Dataset | Accuracy obtained | Pros | Cons |
|--------|-----------------|------------|--------------|------------|------------|
| [@nemati2018] | Interpretable model on 65 hourly features (AISE) | Emory ICUs; MIMIC-III for validation | AUROC 0.83 to 0.85, 4 to 12 h ahead | Interpretable; external cohort | Centralised; no uncertainty or privacy |
| [@fleuren2020] | Meta-analysis of 130 models from 28 studies | Mixed ICU, ward and ED cohorts | AUROC 0.68 to 0.99 (ICU) | Broad evidence | Heterogeneous definitions; few deployed |
| [@wong2021] | External validation of the Epic Sepsis Model | 38,455 hospitalisations, Michigan Medicine | AUROC 0.63; 67% of septic patients missed | Real deployment evidence | Shows failure at a new site; no remedy |
| [@shashikumar2021composer] | Deep model with conformal out-of-distribution abstention (COMPOSER) | 515,720 patients, six ICU and ED cohorts | AUROC 0.925 to 0.953 (ICU) | Fewer false alarms; external cohorts | Centralised; no sensitivity guarantee |
| [@dalal2025] | Time-series deep learning with conformal prediction | MIMIC-IV; eICU for validation | AUROC 0.96 to 0.99; 57% fewer false alarms | External validation | Centralised; mostly non-ICU; no site guarantee |
| [@rajendran2023] | Local, pooled and federated models | Multi-hospital ICU records | Federated above local (per-site values) | Analyses heterogeneity | No uncertainty; no new-site test |
| [@pan2024adaptive] | Adaptive federated learning with stable and site-specific features | Seven eICU hospitals | Macro AUROC 0.783 (sepsis) | Handles site drift | Site sub-model unavailable for a new site |
| [@zhu2025fedweight] | Density-ratio reweighting toward target site (FedWeight) | eICU; MIMIC-III | Above FedAvg and FedProx (per target) | Uses unlabelled target data | No threshold guarantee |
| [@alam2023fedsepsis] | Federated multimodal deep learning on edge devices (FedSepsis) | EHR with clinical notes | AUROC 0.9935; AUPRC 0.9655 | Low-cost devices | Needs notes; no uncertainty |
| [@chang2026] | Federated knowledge graph, temporal transformer and meta-learning | MIMIC-IV; eICU | AUC 0.956 | Multi-centre | Preprint; no uncertainty or DP |
| [@lu2023fcp] | Federated conformal prediction | Benchmark data | Coverage guarantee for existing clients | Distribution-free | No guarantee for a new client |
| [@lee2023hcp] | Hierarchical conformal prediction | Simulation and benchmark data | Coverage at least 1 − α for a new group | Exact, finite sample | Patient-averaged; alerts everyone when α(m+1) < 1 |
| This work | Site-robust histogram conformal threshold with federated BiLSTM and XGBoost | CinC 2019, six sites | New site below 80% target in 12% of evaluations (bound 16.7%); AUROC 0.810 and 0.811 | Site-level guarantee; histograms only; DP; few-shot | Two hospitals; alarm burden at strict targets |

Three gaps follow from this review. First, federated sepsis models report discrimination but no guarantee on the sensitivity a hospital receives, so a threshold that looked safe in development can fail silently, as the external validation of the Epic Sepsis Model showed. Second, federated conformal methods protect only the hospitals that calibrated the threshold, while hierarchical methods give a guarantee averaged over patients that becomes trivial in small federations. Third, differential privacy, alarm burden and subgroup performance are rarely studied together with calibration at a new site.

The proposed work closes these gaps in one design. Thresholds are computed from score histograms, so no individual score leaves a site. The site-robust level and the leave-one-source-out threshold give a per-hospital guarantee of 1 − 1/(m+1), and a few labelled patients tighten it. The evaluation measures this guarantee together with differential privacy, alarm episodes and subgroup sensitivity under a leave-one-site-out protocol.

# 3. Proposed methodology

A simple check inside the federation shows why the threshold needs its own design. When the threshold computed from five source sites at an 80% sensitivity target is applied to the sixth, left-out site, the target is missed in 48% of evaluations, and at the worst site (hospital B, unit not recorded) the mean sensitivity is only 0.687 (Section 4.3). The model is the same at every site; what fails is the assumption that the new site's septic patients score like the pooled source patients. The methodology is built around this failure.

Section 3.1 gives an overview and Figure 1 the architecture. Sections 3.2 and 3.3 describe the data and the labelling, Sections 3.4 and 3.5 the alert models and their federated, differentially private training, and Section 3.6 the patient-level alert score. Sections 3.7 to 3.9 present the histogram-based calibration, the site-robust threshold and its guarantee. Sections 3.10 to 3.14 cover the baselines, explainability, metrics, training configuration and the full workflow.

## 3.1 Overview of the proposed work

The proposed work targets the gap identified in Section 2.4: an alert threshold that keeps its promised sensitivity at a hospital that joins the federation after the model and threshold were built.

The proposed work treats calibration as a problem at the level of the site. Each hospital trains the alert models locally and sends model updates to a server. For calibration, each hospital sends only a histogram of the alert scores of its septic patients. The server runs a leave-one-site-out check inside the federation, picks the most demanding calibration level that every source site survives, and releases the most cautious of the leave-one-source-out thresholds. A hospital that joins later can use this threshold on day one, and it can tighten the threshold once a few of its own septic patients are labelled.

The overall architecture is presented in Figure 1. Source sites train a bidirectional LSTM with FedAvg and a gradient-boosted tree model by federated tree bagging; the server averages the two models' probabilities. In a separate step, sites send histograms of patient-level alert scores, from which the server computes the robust level and the zero-shot threshold. The new site applies that threshold directly or combines it with its own few-shot threshold.

![Figure 1. No patient record leaves a site: the proposed federated early-warning system exchanges only model parameters and score histograms. Source sites exchange model parameters for training and score histograms for calibration; no patient record leaves a site.](figures/fig1_architecture.png){width=6.3in}

## 3.2 Dataset description

The study uses the PhysioNet/Computing in Cardiology Challenge 2019 database [@reyna2020; @goldberger2000], summarised in Table 2. It contains hourly records of 40,336 adult ICU stays from two hospital systems, labelled with the Sepsis-3 definition [@singer2016]. Hospital A contributes 20,336 stays (1,790 septic, 8.8%) and hospital B 20,000 stays (1,142 septic, 5.7%), for 1,552,210 patient-hours.

: Table 2. Data used in the study.

| Data type | Source | Variables used | Temporal resolution | Link |
|------------------|--------------|----------------------|-----------|---------------------|
| ICU electronic health records, hospital A (Beth Israel Deaconess Medical Center) | PhysioNet/CinC Challenge 2019, training set A | 8 vital signs, 26 laboratory values, age, sex, ICU unit, time from hospital to ICU admission | Hourly, whole ICU stay | <https://physionet.org/content/challenge-2019/1.0.0/> |
| ICU electronic health records, hospital B (Emory University Hospital) | PhysioNet/CinC Challenge 2019, training set B | Same 39 raw variables as hospital A | Hourly, whole ICU stay | <https://physionet.org/content/challenge-2019/1.0.0/> |

Each hospital was split into six federated sites by ICU unit: medical ICU (MICU), surgical ICU (SICU) and stays with no unit recorded. The six sites hold 5,344 (A-MICU), 5,470 (A-SICU), 9,522 (A-unknown), 6,923 (B-MICU), 6,982 (B-SICU) and 6,095 (B-unknown) stays, with 222 to 992 septic patients each. Within every hospital, patients were divided into training (60%), calibration (20%) and test (20%) sets, stratified by sepsis. Splits are by patient, so no stay contributes hours to two sets.

## 3.3 Preprocessing and labelling

Preprocessing runs inside each site and uses only past values. Physiological values are clipped to plausible ranges and carried forward within the stay. Each of the 34 time-varying variables yields three inputs: the carried-forward value, a measured flag and the hours since the last measurement. Together with five static variables and an unknown-unit flag, the model receives 108 inputs per hour. Values are standardised with statistics from the site's own hospital training patients, as represented in Equation (1):

$$\tilde{x}_{p,t,i} = \frac{x_{p,t,i} - \mu_{h,i}^{\mathrm{tr}}}{\sigma_{h,i}^{\mathrm{tr}}}$$

Here $x_{p,t,i}$ is input $i$ of patient $p$ at hour $t$, and $\mu_{h,i}^{\mathrm{tr}}$ and $\sigma_{h,i}^{\mathrm{tr}}$ are its mean and standard deviation over the training patients of hospital $h$. Fitting the statistics on training patients only keeps calibration and test patients out of every learned quantity.

The time since the last measurement is computed causally and capped, as represented in Equation (2):

$$\delta_{p,t,i} = \min\left(t - \max\{s \le t : m_{p,s,i} = 1\},\; 48\right)$$

where $m_{p,s,i} \in \{0,1\}$ is the measured flag of variable $i$ at hour $s$. The cap of 48 h, also used when a variable has never been measured, matches the length of the model window and keeps the input bounded.

The sepsis onset of a septic patient is taken as $\tau_p = t_p^{\mathrm{lab}} + 6$, where $t_p^{\mathrm{lab}}$ is the first hour with a positive challenge label, because the challenge labels positive from 6 h before onset [@reyna2020]. The hourly training target is represented in Equation (3):

$$y_{p,t} = \mathbf{1}\left[\tau_p - H \le t < \tau_p\right], \qquad H = 6\ \mathrm{h}$$

where $\mathbf{1}[\cdot]$ is the indicator function and $H$ is the warning horizon. Hours at or after onset are removed from training and evaluation, so the model only learns to warn before onset. Evaluation is restricted to the first 72 h of each stay, as represented in Equation (4):

$$\mathcal{E} = \{(p,t) : t < 72,\; t < \tau_p,\; \tau_p < 72 \text{ or } p \text{ non-septic}\}$$

The 72 h window removes a known shortcut in this database: stays longer than about three days are mostly septic, so stay length alone would inflate discrimination.

## 3.4 Alert models

### 3.4.1 Bidirectional LSTM

The sequence model reads the 48 hours that end at the prediction hour [@hochreiter1997]. Each hour is embedded together with a validity flag that marks padding before admission, as represented in Equation (5):

$$\mathbf{e}_{t} = \mathrm{ReLU}\left(\mathbf{W}_{e}\,[\tilde{\mathbf{x}}_{t};\, v_{t}] + \mathbf{b}_{e}\right)$$

where $\tilde{\mathbf{x}}_t \in \mathbb{R}^{108}$ is the input vector at window position $t$, $v_t \in \{0,1\}$ is 1 for a real hour and 0 for padding, and $\mathbf{W}_e$ and $\mathbf{b}_e$ are the embedding weights and bias. Passing the validity flag as an input, instead of only masking, lets the network tell a short stay from a long stable one. A bidirectional LSTM with hidden size 64 per direction produces the states represented in Equation (6):

$$\mathbf{h}_t = \left[\overrightarrow{\mathrm{LSTM}}(\mathbf{e}_{1:t});\; \overleftarrow{\mathrm{LSTM}}(\mathbf{e}_{t:L})\right]$$

where $L = 48$ is the window length. Because the window ends at the prediction hour, the backward pass sees no future data. The window summary combines the last state with a mean over real hours, as represented in Equation (7):

$$\mathbf{z} = \left[\mathbf{h}_L;\; \frac{\sum_{t=1}^{L} v_t\,\mathbf{h}_t}{\max\left(1, \sum_{t=1}^{L} v_t\right)}\right]$$

The masked mean, added to the usual last-state readout, keeps information from early hours that the LSTM may forget. The predicted probability is represented in Equation (8):

$$\hat{p}^{\,\mathrm{L}}_{p,t} = \sigma\left(\mathbf{w}_o^{\top}\,\mathrm{ReLU}(\mathbf{W}_z \mathbf{z} + \mathbf{b}_z) + b_o\right)$$

where $\sigma$ is the logistic function and $\mathbf{W}_z$, $\mathbf{b}_z$, $\mathbf{w}_o$ and $b_o$ are the weights of the output head, with dropout 0.2 between layers. Positive hours are rare (about 1% of evaluated hours), so each epoch keeps every positive hour and draws ten negative hours per positive hour afresh. The loss over a mini-batch $\mathcal{B}$ of these hours is represented in Equation (9):

$$\mathcal{L}(\theta) = -\frac{1}{|\mathcal{B}|}\sum_{(p,t)\in\mathcal{B}} \omega_{p}\left[y_{p,t}\log \hat{p}_{p,t} + (1-y_{p,t})\log(1-\hat{p}_{p,t})\right]$$

where $\theta$ denotes the network weights and $\omega_p$ is a patient weight. In the proposed models $\omega_p = 1$; the FedWeight baseline in Section 3.9 sets it from density ratios.

### 3.4.2 Federated gradient-boosted trees

The tree model uses the 108 inputs of the current hour and 48 causal trend features: for 16 key variables, the mean over the last 6 h and 24 h and the change over 6 h. The causal mean is represented in Equation (10):

$$\bar{x}^{(w)}_{p,t,i} = \frac{1}{t - s_w + 1}\sum_{s = s_w}^{t} \tilde{x}_{p,s,i}, \qquad s_w = \max(t - w + 1,\; t_p^{0})$$

where $w \in \{6, 24\}$ hours and $t_p^{0}$ is the first hour of the stay, so the mean never reaches into another patient's record. XGBoost [@chen2016xgboost] is trained by federated tree bagging. In every round each of the $K$ clients grows $J$ trees on top of the current global model, and the server appends all new trees, as represented in Equation (11):

$$F^{(r+1)}(\mathbf{x}) = F^{(r)}(\mathbf{x}) + \frac{\eta}{K}\sum_{k=1}^{K}\sum_{j=1}^{J} f^{(r+1)}_{k,j}(\mathbf{x})$$

where $F^{(r)}$ is the global log-odds after round $r$, $f^{(r+1)}_{k,j}$ is the $j$-th tree grown by client $k$, and $\eta$ is the learning rate. Dividing the learning rate by $K$ makes the summed client trees take one step of the size a single learner would take, which keeps training stable as the federation grows. Only tree structures and leaf values leave a client.

### 3.4.3 Ensemble

The deployed risk score averages the two federated models, as represented in Equation (12):

$$\hat{p}_{p,t} = \tfrac{1}{2}\left(\hat{p}^{\,\mathrm{L}}_{p,t} + \hat{p}^{\,\mathrm{X}}_{p,t}\right)$$

where $\hat{p}^{\,\mathrm{X}}_{p,t}$ is the probability of the federated XGBoost model. The two models make partly different errors, which reduces alarms on non-septic patients (Section 4.1).

## 3.5 Federated training and privacy

The BiLSTM is trained with FedAvg [@mcmahan2017] using the Flower framework [@beutel2020flower]. After local training in round $r$, the server combines client weights as represented in Equation (13):

$$\theta^{(r+1)} = \sum_{k=1}^{K} \frac{n_k}{n}\,\theta_k^{(r+1)}$$

where $\theta_k^{(r+1)}$ are the weights of client $k$ after one local epoch, $n_k$ is its number of training examples in that epoch and $n = \sum_k n_k$. The FedProx baseline [@li2020fedprox] adds a proximal term to each local objective, as represented in Equation (14):

$$\min_{\theta}\; \mathcal{L}_k(\theta) + \frac{\mu}{2}\left\lVert \theta - \theta^{(r)} \right\rVert_2^2$$

where $\mathcal{L}_k$ is the loss of Equation (9) on client $k$ and $\mu = 0.01$. The global model of the round with the best validation AUPRC, computed on a fixed 10% of each client's training patients, is kept.

Privacy is provided by DP-SGD [@abadi2016] with the patient as the protected unit. At each step every patient is sampled independently with probability $q$, one window is drawn per sampled patient, and the update is represented in Equation (15):

$$\tilde{\mathbf{g}} = \frac{1}{qN}\left(\sum_{p \in \mathcal{S}} \frac{\mathbf{g}_p}{\max\left(1, \lVert \mathbf{g}_p \rVert_2 / C\right)} + \mathcal{N}\!\left(0, \sigma_{\mathrm{dp}}^2 C^2 \mathbf{I}\right)\right)$$

where $\mathcal{S}$ is the sampled set, $\mathbf{g}_p$ is the gradient of patient $p$'s window, $C = 1$ is the clipping norm, $N$ is the number of training patients at the site, and $\sigma_{\mathrm{dp}}$ is the noise multiplier. Sampling one window per patient, rather than many hours, makes the guarantee hold per patient and not merely per hour. The noise multiplier is the smallest value whose Rényi accountant [@mironov2017; @yousefpour2021opacus] gives the target budget, as represented in Equation (16):

$$\varepsilon\left(\sigma_{\mathrm{dp}}, q, T, \delta\right) \le \varepsilon^{\star}, \qquad \delta = 10^{-5}$$

where $T$ is the total number of local steps over all rounds and $\varepsilon^{\star} \in \{1, 3, 8\}$ is the target privacy budget.

## 3.6 Patient-level alert score

Hourly scores flicker. An alert therefore requires two consecutive high hours, which is represented in Equation (17):

$$s_{p,t} = \min\left(\hat{p}_{p,t},\; \hat{p}_{p,t-1}\right)$$

with $\hat{p}_{p,0}$ treated as 0. The quantity that a hospital cares about is whether a septic patient is warned in time, so each septic patient receives one warning score, represented in Equation (18):

$$S_p = \max\left\{ s_{p,t} : (p,t) \in \mathcal{E},\; 0 < \tau_p - t \le 48 \right\}$$

which is the highest alert score in the 48 h before onset. A threshold $u$ alerts patient $p$ in time when $S_p \ge u$. Working with one score per patient, instead of correlated hours, is what makes the exchangeability arguments below valid. The sensitivity of site $j$ at threshold $u$ is represented in Equation (19):

$$c_j(u) = \frac{1}{|\mathcal{P}_j|}\sum_{p \in \mathcal{P}_j} \mathbf{1}\left[S_p \ge u\right]$$

where $\mathcal{P}_j$ is the set of septic patients of site $j$ with at least one hour in the warning window. A site meets the target when $c_j(u) \ge 1 - \alpha$.

## 3.7 Histogram-based federated conformal calibration

No site reveals individual scores. Site $j$ sends only a histogram of its septic patients' warning scores on fixed bins, represented in Equation (20):

$$\mathbf{h}_j[b] = \sum_{p \in \mathcal{P}_j} \mathbf{1}\left[\beta_b \le S_p < \beta_{b+1}\right], \qquad b = 1, \ldots, 2000$$

where $\beta_1 = 0 < \beta_2 < \cdots < \beta_{2001} = 1$ are equally spaced bin edges. For a set of sites $R$ and a level $a$, the federated conformal threshold is represented in Equation (21):

$$T_R(a) = \begin{cases} \beta_{b^{\star}}, & b^{\star} = \min\left\{ b : \sum_{j \in R}\sum_{b' \le b} \mathbf{h}_j[b'] \ge \lfloor a(n_R+1) \rfloor \right\} \\ -\infty, & \lfloor a(n_R+1) \rfloor < 1 \end{cases}$$

where $n_R$ is the total number of septic patients in $R$ and $-\infty$ means alerting on every patient. Returning the lower edge of the bin, instead of the exact order statistic, can only lower the threshold, so the discretisation never weakens the guarantee. For patients exchangeable with those in $R$, this threshold reaches sensitivity at least $1 - a$ [@vovk2005]. The naive federated baseline deploys $T_S(\alpha)$ from all source sites $S$, in the spirit of federated conformal prediction [@lu2023fcp].

## 3.8 Site-robust calibration for a new site

The naive threshold assumes that the new site's septic patients look like the pooled source patients. The proposed method instead tests calibration across sites inside the federation. For a level $a$, each source site $i$ is checked against the threshold computed from the other sources, and the robust level is the largest level that every source passes, as represented in Equation (22):

$$a^{\star} = \max\left\{ a \in \mathcal{G} : c_i\!\left(T_{S \setminus \{i\}}(a)\right) \ge 1 - \alpha \;\; \forall\, i \in S \right\}$$

where $\mathcal{G} = \{0, 0.0025, \ldots, \alpha\}$ is a grid of candidate levels and $c_i$ is computed from site $i$'s histogram. Level 0 always passes, so $a^{\star}$ exists. The zero-shot threshold for the new site is the lowest leave-one-source-out threshold at that level, as represented in Equation (23):

$$u^{\star} = \min_{l \in S} \; T_{S \setminus \{l\}}\!\left(a^{\star}\right)$$

Taking the minimum over the $m$ leave-one-source-out thresholds, rather than one threshold from all sources, is the refinement that makes the guarantee of Section 3.9 provable. It costs about two extra non-septic patients alarmed per hundred (Section 4.3).

Once the new site has $k$ labelled septic patients with scores $S_{(1)} \le \cdots \le S_{(k)}$, it also has its own conformal threshold, represented in Equation (24):

$$u^{\mathrm{loc}}_k = S_{(\lfloor \alpha (k+1) \rfloor)}$$

which is $-\infty$ when $\lfloor \alpha(k+1) \rfloor < 1$. The few-shot threshold is represented in Equation (25):

$$u_k = \min\left(u^{\star},\; u^{\mathrm{loc}}_k\right)$$

A lower threshold alerts on a superset of patients, so $u_k$ keeps both the site-level guarantee of $u^{\star}$ and the usual patient-level guarantee of $u^{\mathrm{loc}}_k$.

## 3.9 Site-level guarantee

Let the $m$ source sites and the new site $n$ be indexed $1, \ldots, m+1$.

**Assumption 1 (site exchangeability).** The septic-score histograms $(\mathbf{h}_1, \ldots, \mathbf{h}_{m+1})$ of the $m+1$ sites are exchangeable.

The assumption holds when sites are drawn independently from a population of hospitals, patients are drawn within each site, and the alert model does not depend on these patients [@dunn2023; @lee2023hcp].

**Theorem 1.** Under Assumption 1, the zero-shot threshold of Equation (23) satisfies the bound represented in Equation (26):

$$\Pr\left( c_n(u^{\star}) \ge 1 - \alpha \right) \ge 1 - \frac{1}{m+1}$$

The same bound holds for the few-shot threshold $u_k$, since $u_k \le u^{\star}$ and $c_n$ is non-increasing.

*Proof.* For sites $j \ne l$, define the largest level at which site $j$ meets the target when the threshold comes from all sites except $j$ and $l$, as represented in Equation (27):

$$B(j,l) = \max\left\{ a \in \mathcal{G} : c_j\!\left(T_{[m+1]\setminus\{j,l\}}(a)\right) \ge 1 - \alpha \right\}$$

Because $T$ is non-decreasing in $a$ and $c_j$ is non-increasing in the threshold, the levels at which source $i$ passes form the set $\{a \in \mathcal{G} : a \le B(i,n)\}$, so $a^{\star} = \min_{i \in S} B(i,n)$. If the new site fails, then $c_n(T_{[m+1]\setminus\{n,l\}}(a^{\star})) < 1-\alpha$ for every source $l$, because $u^{\star}$ is at most each of these thresholds. Hence $B(n,l) < a^{\star} \le B(l,n)$ for every $l$. Let $F_j$ be the event that site $j$ fails when it plays the new site. If $F_j$ and $F_k$ both occurred for $j \ne k$, then $B(j,k) < B(k,j)$ and $B(k,j) < B(j,k)$, a contradiction. So at most one site can fail. $F_j$ is the same function of $\mathbf{h}_j$ and the unordered set of the other histograms for every $j$, so exchangeability gives $\Pr(F_1) = \cdots = \Pr(F_{m+1})$, and $(m+1)\Pr(F_n) \le 1$. $\square$

**Remark 1.** The guarantee concerns the realised sensitivity of the new hospital as a whole. Hierarchical conformal prediction (HCP) instead bounds the probability that a random patient from a new site is missed, averaged over sites [@lee2023hcp]; a site-level statement does not follow from it.

## 3.10 Baselines

Model baselines are central training on pooled data, local training at one hospital, FedAvg, FedProx and federated XGBoost with default and tuned settings. The tuned XGBoost settings were chosen by a 60-configuration random search on federated validation AUPRC.

Calibration baselines are the naive federated threshold $T_S(\alpha)$, a local threshold from $k = 10$ labelled patients, and three hierarchical methods. Let $\hat{F}_j(u)$ be the share of site $j$'s septic patients with $S_p < u$. HCP [@lee2023hcp] gives each source site equal weight and adds one site-sized mass at the never-alert end, which in the present notation is represented in Equation (28):

$$u^{\mathrm{HCP}} = \max\left\{ u : \frac{1}{m}\sum_{j \in S} \hat{F}_j(u) \le \frac{\alpha(m+1) - 1}{m} \right\}$$

which equals $-\infty$ when $\alpha(m+1) < 1$. CDF pooling [@dunn2023] replaces the right-hand side by $\alpha$, and repeated subsampling [@dunn2023] applies Equation (28) to one patient drawn per site, repeated 200 times. All three were computed from the same histograms and checked against an exact implementation.

The published federated sepsis baseline is FedWeight [@zhu2025fedweight], which adapts the model rather than the threshold. The new site fits a variational autoencoder [@kingma2014vae] to the per-patient mean inputs of its unlabelled patients, each source site fits its own, and source patients are reweighted as represented in Equation (29):

$$\omega_p = \frac{\exp\left(\mathrm{clip}\left(\lambda\left[\log \hat{q}_n(\bar{\mathbf{x}}_p) - \log \hat{q}_k(\bar{\mathbf{x}}_p)\right] - \mathrm{med}_k,\; -3,\; 3\right)\right)}{\mathrm{mean}_{p' \in k}\,\exp(\cdot)}$$

where $\hat{q}_n$ and $\hat{q}_k$ are the evidence lower bounds of the new site's and source site $k$'s autoencoders, $\bar{\mathbf{x}}_p$ is patient $p$'s mean input vector, $\lambda = 1$, and $\mathrm{med}_k$ is the median log-ratio at site $k$. Centring and clipping the log-ratio were added because unclipped ratios in 108 dimensions put nearly all weight on a few patients; the effective sample size stayed at about 45% per source site. The weights enter Equation (9).

## 3.11 Explainability

The tree model is explained with exact TreeSHAP [@lundberg2017; @lundberg2020]. The attribution of input $i$ is the Shapley value represented in Equation (30):

$$\phi_i = \sum_{Q \subseteq \mathcal{F}\setminus\{i\}} \frac{|Q|!\,(|\mathcal{F}|-|Q|-1)!}{|\mathcal{F}|!}\left[f_{Q\cup\{i\}}(\mathbf{x}) - f_{Q}(\mathbf{x})\right]$$

where $\mathcal{F}$ is the set of 156 tree inputs and $f_Q$ is the model's expected log-odds when only the inputs in $Q$ are known. The BiLSTM is explained with integrated gradients [@sundararajan2017], summed over the 48 window positions, as represented in Equation (31):

$$\mathrm{IG}_i(\mathbf{X}) = \sum_{t=1}^{L} \left(X_{t,i} - X'_{t,i}\right)\frac{1}{M}\sum_{q=1}^{M} \frac{\partial g\left(\mathbf{X}' + \tfrac{q}{M}(\mathbf{X} - \mathbf{X}')\right)}{\partial X_{t,i}}$$

where $\mathbf{X}$ is the input window, $\mathbf{X}' = \mathbf{0}$ is the baseline (the training mean after standardisation), $g$ is the logit and $M = 32$ is the number of integration steps. Attributions of the value, measured flag, time-since-measured and trend inputs of a variable are summed into one clinical variable, and each model's importances are normalised to sum to one.

## 3.12 Evaluation metrics

Discrimination is measured on hours in $\mathcal{E}$ of the test patients. The area under the ROC curve is represented in Equation (32):

$$\mathrm{AUROC} = \frac{1}{|\mathcal{Y}^{+}|\,|\mathcal{Y}^{-}|}\sum_{a \in \mathcal{Y}^{+}}\sum_{b \in \mathcal{Y}^{-}} \mathbf{1}\left[\hat{p}_a > \hat{p}_b\right]$$

where $\mathcal{Y}^{+}$ and $\mathcal{Y}^{-}$ are the positive and negative hours. The area under the precision-recall curve is represented in Equation (33):

$$\mathrm{AUPRC} = \sum_{r} \left(\mathrm{Rec}_r - \mathrm{Rec}_{r-1}\right)\mathrm{Prec}_r$$

where $\mathrm{Prec}_r$ and $\mathrm{Rec}_r$ are precision and recall at the $r$-th distinct score threshold. Alarm burden is reported as the share of non-septic patients who receive at least one alert, represented in Equation (34):

$$\mathrm{NSA}(u) = \frac{1}{|\mathcal{N}|}\sum_{p \in \mathcal{N}} \mathbf{1}\left[\max_{t:(p,t)\in\mathcal{E}} s_{p,t} \ge u\right]$$

where $\mathcal{N}$ is the set of non-septic patients. Repeat alerts are counted as episodes, represented in Equation (35):

$$\mathrm{EPD}(u) = \frac{24}{\sum_p |\mathcal{E}_p|}\sum_{(p,t)\in\mathcal{E}} \mathbf{1}\left[s_{p,t} \ge u\right]\prod_{d=1}^{\min(6,\,t)} \mathbf{1}\left[s_{p,t-d} < u\right]$$

which counts an alert only after six silent hours and divides by patient-days. For model comparison, NSA is reported at the threshold that gives 80% patient-level sensitivity at each hospital.

Calibration is assessed by leave-one-site-out evaluation. Each of the six sites in turn plays the new site, and its model is trained on the other five. In each of $R = 300$ repetitions, every site's held-out patients (its calibration and test sets) are split at random into two halves; sources calibrate on one half and the new site is evaluated on its other half. The below-target rate is represented in Equation (36):

$$\mathrm{BTR} = \frac{1}{6R}\sum_{j=1}^{6}\sum_{r=1}^{R} \mathbf{1}\left[c_{j}^{(r)}(u_{j}^{(r)}) < 1 - \alpha\right]$$

where $u_j^{(r)}$ is the threshold that a method gives for new site $j$ in repetition $r$ and $c_j^{(r)}$ is computed on its evaluation half. Theorem 1 bounds this rate by $1/(m+1) = 1/6$ when sites are exchangeable. The worst-site sensitivity is represented in Equation (37):

$$c_{\min} = \min_{j} \frac{1}{R}\sum_{r=1}^{R} c_j^{(r)}\left(u_j^{(r)}\right)$$

Every experiment was repeated with three seeds, which change model initialisation, sampling and the calibration splits. Results are reported as mean and 95% confidence interval, represented in Equation (38):

$$\bar{z} \pm t_{0.975,\,2}\,\frac{s_z}{\sqrt{3}}$$

where $\bar{z}$ and $s_z$ are the mean and standard deviation over seeds and $t_{0.975,2} = 4.30$.

## 3.13 Training configuration

The training settings of all models are listed in Table 3.

: Table 3. Training configuration.

| Component | Setting |
|---------------|-------------------------------------------|
| BiLSTM | 48 h window, 108 inputs, embedding and hidden size 64 per direction, one layer, dropout 0.2 |
| BiLSTM optimisation | AdamW, learning rate 0.001, weight decay 0.0001, batch 512, gradient clipping 1.0, 10 negatives per positive per epoch |
| Central and local BiLSTM | Up to 15 epochs, early stopping with patience 3 on validation AUPRC |
| FedAvg / FedProx | 2 hospital clients, 12 rounds, 1 local epoch; leave-one-site-out models: 5 site clients, 8 rounds; FedProx mu = 0.01 |
| Federated XGBoost (tuned) | Depth 6, minimum child weight 20, lambda 1, subsample 1.0, column sample 0.4, learning rate 0.05, 10 trees per client per round, up to 80 rounds, patience 10, 30 negatives per positive, GPU histogram method |
| DP-SGD | Patient-level Poisson sampling, 1,024 expected patients per step, one window per patient (a positive window with probability 0.3 when available), 40 local steps per round, clipping norm 1.0, delta 1e-5, epsilon 1, 3 or 8, learning rate 0.003, 12 or 24 rounds |
| Calibration | 2,000 histogram bins, level grid step 0.0025, targets 80% and 90%, 2-hour persistence rule, 6 h episode suppression, 300 repetitions |
| FedWeight baseline | VAE with 64 hidden and 16 latent units, 200 epochs, lambda = 1, log-ratio clipped to [-3, 3] |
| Explainability | 1,000 positive and 1,000 negative test hours; 32 integration steps |
| Hardware | One laptop GPU (4 GB) and CPU; all runs repeated with seeds 0, 1 and 2 |

## 3.14 Proposed workflow algorithm

The complete workflow is summarised as Algorithm 1, with each step tied to its equations.

: Algorithm 1. Federated early warning with site-robust calibration.

| Step | Operation |
|------|------------------------------------------------------|
| Input | Source sites $S$ with $m$ members; target sensitivity $1-\alpha$; new site $n$ |
| 1 | Each site cleans and standardises its records and builds labels (Equations 1 to 4). |
| 2 | Sites train the BiLSTM with FedAvg, optionally with DP-SGD (Equations 5 to 9, 13, 15, 16). |
| 3 | Sites train XGBoost by tree bagging on current and trend inputs (Equations 10 and 11). |
| 4 | The server releases the ensemble model (Equation 12). |
| 5 | Each source site scores its calibration patients, forms warning scores and sends one histogram (Equations 17, 18, 20). |
| 6 | For each level in the grid, the server checks every source against the threshold of the other sources (Equations 19, 21). |
| 7 | The server sets the robust level as the largest passing level (Equation 22). |
| 8 | The server releases the lowest leave-one-source-out threshold (Equation 23). |
| 9 | The new site alerts when the persistence score reaches the threshold (Equations 17, 23). |
| 10 | After $k$ septic patients are labelled, the new site uses the few-shot threshold (Equations 24, 25). |
| Output | Model and threshold with new-site guarantee $1 - 1/(m+1)$ (Equation 26) |

# 4. Results and discussion

The results follow the questions a hospital would ask before joining. Section 4.1 asks whether federation helps at the participating hospitals and Section 4.2 what differential privacy costs. Sections 4.3 and 4.4 test calibration at a new site, first across methods and then across models. Section 4.5 checks Theorem 1 where its assumption holds exactly, Sections 4.6 and 4.7 examine subgroups and explanations, and Section 4.8 discusses the findings and limitations.

## 4.1 Discrimination at the participating hospitals

Federation recovered most of what pooling the data would give, as Table 4 shows. A model trained only at hospital A reached an AUROC of 0.798 at its own hospital but 0.684 at hospital B; the model trained at hospital B dropped from 0.785 to 0.659 in the other direction. FedAvg stayed close to central training at hospital A (0.797 against 0.801) and lost about 0.03 at hospital B. FedProx closed most of that gap (0.781).

: Table 4. Hospital-level results on test patients, first 72 h of stay (mean ± SD over three seeds). NSA80: share of non-septic patients alerted at the threshold giving 80% patient-level sensitivity at that hospital. Bold: best federated value.

| Model | AUROC A | AUROC B | AUPRC A | AUPRC B | NSA80 A | NSA80 B |
|----------------------|-------------|-------------|---------|---------|---------|---------|
| Central (pooled data) | 0.801 ± 0.003 | 0.785 ± 0.016 | 0.055 | 0.038 | 43.9% | 49.0% |
| Local, hospital A only | 0.798 ± 0.006 | 0.684 ± 0.019 | 0.055 | 0.020 | 46.0% | 68.9% |
| Local, hospital B only | 0.659 ± 0.004 | 0.785 ± 0.006 | 0.021 | 0.038 | 68.5% | 50.4% |
| FedAvg BiLSTM | 0.797 ± 0.006 | 0.758 ± 0.005 | 0.056 | 0.034 | 46.8% | 55.4% |
| FedProx BiLSTM | 0.798 ± 0.003 | 0.781 ± 0.009 | 0.055 | 0.035 | 46.7% | 50.5% |
| Federated XGBoost, default | 0.770 ± 0.004 | 0.807 ± 0.001 | 0.034 | 0.043 | 50.5% | 39.9% |
| Federated XGBoost, tuned | 0.774 ± 0.008 | 0.812 ± 0.007 | 0.037 | 0.044 | 48.8% | 38.8% |
| Proposed ensemble | **0.810 ± 0.003** | 0.811 ± 0.007 | **0.057** | **0.045** | 44.3% | 42.0% |
| DP FedAvg, epsilon = 1 | 0.608 ± 0.016 | 0.630 ± 0.021 | 0.017 | 0.012 | 79.9% | 72.8% |
| DP FedAvg, epsilon = 3 | 0.643 ± 0.007 | 0.663 ± 0.008 | 0.021 | 0.014 | 73.3% | 66.5% |
| DP FedAvg, epsilon = 8 | 0.681 ± 0.008 | 0.688 ± 0.009 | 0.026 | 0.015 | 67.3% | 66.7% |
| DP FedAvg, epsilon = 8, 24 rounds | 0.724 ± 0.009 | 0.703 ± 0.013 | 0.031 | 0.017 | 60.7% | 64.5% |

The two model families behaved differently at the two hospitals. The BiLSTM was stronger at hospital A and the tree model at hospital B (0.812 against 0.758 for FedAvg). Their average gave the best AUROC at A (0.810) and nearly the best at B (0.811), and it alerted fewer non-septic patients at A than any single federated model (44.3%). Tuning the tree model raised its own AUROC by about 0.005, within seed variation. Absolute AUPRC stays low (0.04 to 0.06) because only about 1% of evaluated hours are positive; the patient-level numbers in the last two columns are the more useful guide to alarm load.

## 4.2 Cost of differential privacy

Patient-level differential privacy came at a clear price, shown in Figure 2. AUROC rose steadily with the budget, from 0.608 at epsilon = 1 to 0.681 at epsilon = 8 at hospital A. Doubling the rounds at epsilon = 8 lifted it to 0.724, still about 0.07 below FedAvg without noise. Hospital B followed the same pattern with a gap of about 0.05. The DP models alerted 61% to 80% of non-septic patients at 80% sensitivity, so in this data set they are better read as a privacy-utility curve than as deployable alert models.

![Figure 2. Discrimination improves with the privacy budget but stays below FedAvg without noise. Privacy-utility trade-off of patient-level DP-SGD (mean ± SD over three seeds). Dashed lines show FedAvg without differential privacy.](figures/fig2_privacy_utility.png){width=6in}

## 4.3 Calibration at a new site

The naive federated threshold failed often at the new site, as Table 5 shows. At an 80% target it left the new site below target in 48.4% of evaluations, and its worst site averaged 0.687 sensitivity. CDF pooling behaved almost identically (46.6%), which agrees with the analysis of Lee, Barber and Willett, who show that pooling only guarantees a level below the target [@lee2023hcp]. Ten labelled local patients were not enough on their own either: the local threshold missed the target in 37.5% of evaluations because a conformal quantile from ten patients is very noisy.

: Table 5. New-site calibration with the proposed ensemble, leave-one-site-out over six sites (mean of three seeds; 95% CI of the below-target rate in brackets). Theorem 1 bound for m = 5: 16.7%. NSA: share of non-septic patients alerted. Episodes per day: alarm episodes per patient-day (Equation 35).

| Target | Method | New-site labels | Below target (%) | Mean sens. | Worst site | NSA (%) | Episodes per day |
|------|----------------|-------|-----------------|--------|-------|-------|--------|
| 80% | Naive federated | 0 | 48.4 [26.4, 70.4] | 0.792 | 0.687 | 53.1 | 0.45 |
| 80% | CDF pooling | 0 | 46.6 [20.0, 73.2] | 0.796 | 0.687 | 53.3 | 0.45 |
| 80% | HCP | 0 | 0.0 | 0.958 | 0.936 | 83.6 | 0.69 |
| 80% | Repeated subsampling | 0 | 0.0 | 0.957 | 0.934 | 83.5 | 0.69 |
| 80% | Local only | 10 | 37.5 [35.4, 39.6] | 0.819 | 0.810 | 59.6 | 0.50 |
| 80% | Proposed zero-shot | 0 | 12.1 [9.4, 14.8] | 0.873 | 0.790 | 67.2 | 0.56 |
| 80% | Proposed few-shot | 10 | 6.4 [4.4, 8.4] | 0.896 | 0.856 | 71.7 | 0.60 |
| 90% | Naive federated | 0 | 51.9 [22.8, 81.0] | 0.894 | 0.849 | 71.3 | 0.60 |
| 90% | HCP | 0 | 0.0 | 1.000 | 1.000 | 100.0 | 0.67 |
| 90% | Local only | 10 | 35.8 [32.0, 39.6] | 0.907 | 0.900 | 75.4 | 0.63 |
| 90% | Proposed zero-shot | 0 | 9.7 [2.2, 17.2] | 0.952 | 0.922 | 82.4 | 0.68 |
| 90% | Proposed few-shot | 10 | 5.2 [1.3, 9.1] | 0.963 | 0.949 | 85.6 | 0.70 |

The proposed zero-shot threshold cut the below-target rate to 12.1% at 80% and 9.7% at 90%, both under the theoretical bound of 16.7%. Adding ten labelled patients halved these rates again, to 6.4% and 5.2%. HCP and repeated subsampling never missed, but they paid for it with alarms: 83.6% of non-septic patients at 80%, against 67.2% for the proposed threshold. At 90% with five sources, $\alpha(m+1) = 0.6 < 1$, so HCP had to alert on every patient. Figure 3 places all methods on this trade-off; the proposed thresholds are the only ones under the bound without alerting on most patients.

![Figure 3. Only the proposed thresholds stay under the Theorem 1 bound without alerting on most non-septic patients. Trade-off between missing the target at a new site and alarm burden (mean and 95% CI over three seeds). The dotted line is the bound of Theorem 1. HCP and repeated subsampling overlap.](figures/fig3_tradeoff.png){width=6.3in}

The site-level view in Figure 4 shows where naive calibration fails. Three of the six sites fell below 80% with the naive threshold, and B-unknown reached only 0.687. The proposed zero-shot threshold lifted every site except B-unknown above the target, and the few-shot threshold brought B-unknown to 0.856.

![Figure 4. The naive threshold leaves three of six sites below the 80% target, and the few-shot threshold lifts all six above it. Mean sensitivity at each left-out site at the 80% target (three seeds, 300 repetitions each).](figures/fig4_by_site.png){width=6.2in}

The provable threshold of Equation (23) was compared with the simpler choice of one threshold from all sources at the robust level. The provable version lowered the below-target rate from 15.3% to 12.1% at 80% and from 13.8% to 9.7% at 90%, for 2.2 and 1.8 extra non-septic patients alarmed per hundred.

## 4.4 Adapting the model is not enough

FedWeight adapts training to the new site and was evaluated under the same protocol in Table 6. It did not improve discrimination at the new site in this data (AUROC 0.734 against 0.747 for FedAvg). With the naive threshold, it still missed the 80% target in 33.4% of evaluations. The proposed threshold reduced this to 4.5%, and the few-shot rule to 2.7%. The result separates two problems. Reweighting changes what the model learns, while the threshold still assumes that the new site's scores look like the sources'. The proposed calibration works on top of any model, including FedWeight.

: Table 6. New-site results by model, 80% target (mean of three seeds over six left-out sites). AUROC is hourly, at the left-out site.

| Model | New-site AUROC | Naive: below target (%) | Naive: NSA (%) | Proposed zero-shot: below target (%) | Proposed zero-shot: NSA (%) | Proposed few-shot: below target (%) | Proposed few-shot: NSA (%) |
|----------------|------------|--------|--------|--------|--------|--------|--------|
| FedAvg BiLSTM | 0.747 ± 0.012 | 42.5 | 63.2 | 7.8 | 76.8 | 4.3 | 79.7 |
| FedWeight BiLSTM | 0.734 ± 0.018 | 33.4 | 72.2 | 4.5 | 87.3 | 2.7 | 88.9 |
| Proposed ensemble | **0.778 ± 0.013** | 48.4 | 53.1 | 12.1 | 67.2 | 6.4 | 71.7 |

The ensemble had the highest new-site AUROC and the lowest alarm burden under every threshold. Its below-target rate under the proposed threshold was higher than that of the weaker models, though still within the bound. Weaker models produce flatter scores, and a flatter score distribution makes any threshold more conservative.

## 4.5 Checking the guarantee under exchangeable sites

The six CinC sites are not a random sample of hospitals. Theorem 1 was therefore also checked in a simulation where the assumption holds exactly. Each simulated site drew its own score distribution (a beta distribution with random parameters) and between 15 and 79 septic patients; 1,500 federations were simulated per setting. The results are reported in Table 7.

: Table 7. Simulated rate at which a new site falls below target (1,500 federations per row).

| Sources m | Target | Bound 1/(m+1) | Naive federated | Site-robust (pooled) | Proposed zero-shot | HCP |
|--------|--------|--------|----------|----------|----------|--------|
| 3 | 90% | 0.250 | 0.359 | 0.163 | 0.109 | 0.000 |
| 3 | 80% | 0.250 | 0.402 | 0.167 | 0.130 | 0.000 |
| 5 | 90% | 0.167 | 0.330 | 0.103 | 0.083 | 0.000 |
| 5 | 80% | 0.167 | 0.373 | 0.091 | 0.078 | 0.123 |
| 10 | 90% | 0.091 | 0.291 | 0.057 | 0.047 | 0.082 |
| 10 | 80% | 0.091 | 0.365 | 0.052 | 0.046 | 0.236 |

The proposed threshold stayed under the bound in every setting, and the naive threshold exceeded it in every setting. HCP is worth a closer look. With ten sources it left 23.6% of new sites below an 80% target, far above the bound, even though its patient-level guarantee still held. A guarantee averaged over patients says little about whether a particular hospital reaches its target, which is the question a hospital asks before switching an alert on.

## 4.6 Subgroups

The guarantee held across patient subgroups at the new site, as shown in Figure 5. With the naive threshold, women (0.772), patients aged 65 to 79 (0.766) and stays with no recorded unit (0.751) fell below the 80% target. With the proposed zero-shot threshold every subgroup met it, the lowest being patients aged 65 to 79 (0.854) and women (0.855). Women had the lowest sensitivity under every method, a small but consistent gap that deserves follow-up in larger data. At the hospital level, a single threshold per hospital also caught patients aged 65 to 79 less often (0.78 at A and 0.75 at B); these hospital-level subgroup results are given in the Supplementary Material.

![Figure 5. The proposed threshold meets the 80% target in all nine subgroups, against four of nine for the naive threshold. Sensitivity by subgroup at the new site (six left-out sites, 100 repetitions, three seeds; mean ± SD over seeds). Dashed line: target.](figures/fig5_subgroups.png){width=6.3in}

## 4.7 What the models rely on

Both models drew on clinically sensible signals, as Figure 6 shows. Heart rate, temperature, FiO2, respiratory rate, white cell count, urea and creatinine ranked in the top group for both, which matches the variables of SIRS and SOFA. The tree model also used lactate, bilirubin and platelets. Rankings were stable: nine of the top ten variables of XGBoost and eight of ten for the BiLSTM were shared by all three seeds, and the two models agreed moderately (Spearman 0.57 over 38 variables).

![Figure 6. Vital signs, inflammatory and renal markers and measurement timing dominate both models. Share of mean absolute attribution by clinical variable (TreeSHAP for federated XGBoost, integrated gradients for the BiLSTM; mean ± SD over three seeds).](figures/fig6_shap.png){width=5.2in}

Two findings matter for transfer between hospitals. First, time since the last measurement carried 45% of the BiLSTM's attribution and 28% of the tree model's. Part of the signal is how often clinicians order tests, and testing habits differ between hospitals and units. Second, the largest single input of the tree model was the time from hospital admission to ICU admission (8%), an admission-pathway proxy rather than physiology. Both are plausible reasons why scores shift between sites and why a threshold calibrated elsewhere fails, and both are reasons to calibrate for the site rather than trust a pooled threshold. The BiLSTM drew 60% of its attribution from the last 6 h of the window and 86% from the last 24 h.

## 4.8 Discussion

The central finding is that calibration, and not only the model, has to be designed for hospitals that join a federation later. A naive federated threshold missed its promised sensitivity at a new site about half the time, and neither a better model (the ensemble), a model adapted to the new site (FedWeight) nor ten local labels fixed this. The proposed threshold needs only histograms, adds one round of communication and comes with a site-level bound that held in every experiment.

The guarantee strengthens as the federation grows. With five sources it is 0.83; with 19 it reaches 0.95. Conversely, HCP becomes useless at strict targets in small federations, because it must alert everyone once $\alpha(m+1) < 1$. In the five-source federation studied here, the proposed threshold saved about 16 alerts on non-septic patients per hundred compared with HCP at the 80% target.

The study has limitations. The six sites are units of two hospitals, not a random sample of hospitals, and the leave-one-site-out models were trained on the sources' training patients, so source sites may look more favourable than a truly new hospital. Both depart from the exchangeability assumption of Theorem 1. The second makes a new site look worse than the sources, so the empirical below-target rates are, if anything, pessimistic for every method. Alarm burden remains high at strict targets (67% to 86% of non-septic patients receive at least one alert over 72 h), which reflects the limited discrimination available in these data. FedWeight was reimplemented from its description and was not tuned on labels from the new site, which the zero-shot setting does not allow. Validation on a multi-hospital database such as eICU would test the guarantee with many more sites.

# 5. Conclusion

A sepsis alert threshold calibrated on the hospitals of a federation does not keep its promised sensitivity at a hospital that joins later. Site-robust calibration from score histograms restored it, with a proven bound of 1 − 1/(m+1) on the probability that the new hospital falls short and at a smaller alarm cost than hierarchical conformal prediction. Few labelled local patients tightened it further. The method is independent of the model and of how the model was trained, so it can be added to existing federated early-warning systems.

**Data availability.** The PhysioNet/Computing in Cardiology Challenge 2019 data are openly available at <https://physionet.org/content/challenge-2019/1.0.0/>.

**Code availability.** [Repository link to be added.]

# References

::: {#refs}
:::
