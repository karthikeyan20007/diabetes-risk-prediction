# Diabetes Risk Prediction & Graph Analysis Explorer

[![Python 3.13](https://img.shields.io/badge/Python-3.13-0B2545.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-134074.svg)](https://streamlit.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-1D4ED8.svg)](https://catboost.ai/)

An interactive machine learning research explorer and educational Streamlit application built for the college minor project *"Do Health-Profile Graphs Improve Diabetes Classification? An Experimental Study Using CatBoost"*.

This repository (`diabetes-risk-prediction`, branch `ui/plain-language-results`) hosts the standalone, deployment-ready web application, all nine frozen CatBoost models (`Control`, `1-Hop`, and `1&2-Hop` across Cohorts `A`, `B1`, and `B2`), fitted preprocessing and similarity-graph artifacts, and saved held-out evaluation tables. It supports **reproducible execution of frozen model inference and inspection of saved Phase 6 evaluation artifacts**; full end-to-end model retraining requires the raw datasets and upstream training scripts maintained outside this deployment package.

---

## Table of Contents

1. [Project Overview and Objectives](#1-project-overview-and-objectives)
2. [Research Question](#2-research-question)
3. [Important Educational and Medical Disclaimer](#3-important-educational-and-medical-disclaimer)
4. [Key Application Features](#4-key-application-features)
5. [Application Modes](#5-application-modes)
6. [Datasets and Cohort Descriptions](#6-datasets-and-cohort-descriptions)
7. [Data Preprocessing and Model Development Overview](#7-data-preprocessing-and-model-development-overview)
8. [Machine Learning Models and Graph Feature Methodology](#8-machine-learning-models-and-graph-feature-methodology)
9. [Research Results and Model Comparison](#9-research-results-and-model-comparison)
10. [Interpretation of Results](#10-interpretation-of-results)
11. [Important Limitations and Potential Sources of Bias](#11-important-limitations-and-potential-sources-of-bias)
12. [Detailed Explanation of the B2 Label-Construction Limitation](#12-detailed-explanation-of-the-b2-label-construction-limitation)
13. [Application Architecture and Project Folder Structure](#13-application-architecture-and-project-folder-structure)
14. [Technology Stack](#14-technology-stack)
15. [Installation Instructions](#15-installation-instructions)
16. [Local Application Execution Instructions](#16-local-application-execution-instructions)
17. [Streamlit Community Cloud Deployment Instructions](#17-streamlit-community-cloud-deployment-instructions)
18. [How to Use the Application](#18-how-to-use-the-application)
19. [Research Reproducibility and Available Artifacts](#19-research-reproducibility-and-available-artifacts)
20. [Future Improvements](#20-future-improvements)
21. [Acknowledgements and References](#21-acknowledgements-and-references)

---

## 1. Project Overview and Objectives

Tabular gradient-boosted decision trees such as CatBoost perform strongly on structured health data. A common hypothesis in clinical and health informatics is that incorporating summaries of similar individuals (a $k$-nearest-neighbor similarity graph over patient or survey profiles) could supply contextual signal that improves classification accuracy.

This project investigates that hypothesis empirically from end to end:

- **Rigorous Experimental Design:** Compares **CatBoost alone (Control)** against **CatBoost + 1-Hop** and **CatBoost + 1&2-Hop** similarity-graph features under strict duplicate-aware grouped cross-validation and leakage-free in-fold preprocessing.
- **Cross-Cohort Replication:** Tests the hypothesis independently across two separate cross-sectional datasets: a large national health survey (**Cohort A — CDC BRFSS 2015**) and a clinical/laboratory dataset evaluated both without lab tests (**Cohort B1**) and with lab tests (**Cohort B2**).
- **Statistical & Calibration Rigor:** Evaluates models primarily via **Average Precision (AP)** with **1,000-group paired bootstrap 95% confidence intervals** for $\Delta\text{AP}$, alongside precision, recall, specificity, Brier score, and 10-bin Expected Calibration Error (ECE).
- **Transparent Interactive Explorer:** Delivers the frozen research models in a plain-language, medically responsible Streamlit dashboard featuring exact per-model TreeSHAP explanations, safe `"Not sure"` uncertainty quantification, a built-in Survey Mode BMI calculator, and honest reporting of null graph gains and Cohort B2 label-construction bias.

---

## 2. Research Question

> **Central Research Question:**  
> *Does incorporating non-label neighborhood summaries from a similarity graph of health profiles improve diabetes status classification compared with using CatBoost on individual health-profile features alone?*

To answer this cleanly:
1. **Control (`Standard`):** CatBoost trained only on the individual's own predictor features.
2. **1-Hop (`Graph`):** CatBoost trained on individual features plus 3 neighborhood summary features computed from the $k$ nearest development-set neighbors (without target labels).
3. **1&2-Hop (`Extended Graph`):** CatBoost trained on individual features plus 1-hop summaries and 3 extended summaries computed over the unique union of 1-hop and 2-hop development-set neighbors (excluding self).

---

## 3. Important Educational and Medical Disclaimer

> **Educational Classification Prototype — Not a Medical Diagnosis**
>
> - This application outputs a **cross-sectional classification estimate** comparing entered inputs against historical patterns recorded at a single point in time in public research datasets.
> - It does **not** diagnose diabetes, confirm whether a user has diabetes, or replace clinical laboratory testing (`HbA1c`, fasting plasma glucose, or oral glucose tolerance testing).
> - Because both datasets are cross-sectional rather than longitudinal follow-up studies, model scores do **not** estimate prospective future diabetes incidence or an individual's personal probability of developing diabetes.
> - The application provides **no medication instructions, treatment plans, or individualized medical advice**. Any health concern should be evaluated by a qualified healthcare professional.

---

## 4. Key Application Features

- **Nine Deployed Frozen Models:** Instant switching across all three model pathways (`Standard Control`, `Graph 1-Hop`, and `Extended Graph 1&2-Hop`) for Cohorts `A`, `B1`, and `B2` with automatic live updates when switching models after a submission.
- **Plain-Language Result Framing & Transparency:** Main result banners avoid technical jargon (`"We couldn't reach a clear result"`, `"This profile is more similar to records labelled with diabetes in the research dataset."`, `"This profile is more similar to records not labelled with diabetes in the research dataset."`), while preserving all numeric scores, frozen cutoffs, and scenario details inside dedicated expanders.
- **Consistent Standard Control Benchmark Reporting:** Benchmark KPI cards explicitly display the **Standard Control** model's held-out test metrics (`AP`, `Brier`, `10-Bin ECE`, `Recall @ Cutoff`, `Precision @ Cutoff`) across all views and never mislabel them as Graph model benchmarks.
- **Safe `"Not sure"` Survey Uncertainty Handling:** Allows `"Not sure"` on 11 optional Cohort A survey fields (`CholCheck`, `Smoker`, `Fruits`, `Veggies`, `HvyAlcoholConsump`, `AnyHealthcare`, `NoDocbcCost`, `MentHlth`, `PhysHlth`, `Education`, `Income`) using empirical Cohort A development-data distributions (18 age/sex/general-health strata, $N = 199,240$) rather than silent single-median substitution:
  - Evaluates all combinations via **exact Cartesian enumeration** when total combinations $\le 64$, or **deterministic empirical sampling** (`seed=42`, capped at `64` scenarios) when combinations $> 64$.
  - Reports weighted score, minimum/maximum score range, and returns **`We couldn't reach a clear result`** (inconclusive / cutoff-sensitive) whenever scenarios cross the frozen cutoff.
- **Built-in Survey Mode BMI Calculator:** Collapsible height (`100.0–250.0 cm`) and weight (`25.0–300.0 kg`) calculator computing $\text{BMI} = \text{weight (kg)} / [\text{height (m)}]^2$ with validation and one-click transfer into the Survey form while retaining manual BMI entry.
- **Exact Per-Model TreeSHAP Explanations:** Diverging top-5 feature influence bar chart and full feature table computed on the active selected model (or scenario-weighted mean/min/max SHAP across `"Not sure"` scenarios).
- **15-Neighbor Contextual Cohort Lookup:** Shows aggregate BMI and hypertension prevalence across the 15 closest anonymized development profiles using non-lab scaled Euclidean distance (`graph_nn_A.joblib` / `graph_nn_B.joblib`), never exposing individual records.
- **Strict Input Validation & Complete-Input Parity:** Enforces Cohort A / B1 / B2 data-dictionary bounds, explicit unit enforcement for B2 (`%` for HbA1c, `mg/dL` for blood glucose), and `"Unknown"` category mapping matching training preprocessing.

---

## 5. Application Modes

The sidebar (`Navigation`) provides four sections alongside `Advanced Research Settings` (`Standard`, `Graph`, and `Extended Graph` model selector):

1. **Survey Mode (`Cohort A`):** Collects all 21 CDC BRFSS 2015 predictors in plain-language survey wording (`What is your age group?`, `What is your sex?`, etc.), includes fictional demo presets (`Test A`, `Test B`, `Test C`), an optional cm/kg BMI calculator, and `"Not sure"` uncertainty support for the 11 optional fields.
2. **Clinical Mode `B1` (Non-Laboratory Profile):** Uses 6 non-laboratory features (`gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`) with explicit `"Unknown"` handling for missing/custom smoking categories.
3. **Clinical Mode `B2` (Laboratory-Assisted Profile):** Uses all 8 Cohort B clinical features (`B1` predictors plus `HbA1c_level` in `%` and `blood_glucose_level` in `mg/dL`), strictly validating accepted units and displaying a prominent diagnostic label-construction warning.
4. **Research Findings & Evaluation (plus `About the Project`):** Displays the master held-out test comparison CSV (`phase6_final_comparison.csv`), the 1,000-group paired bootstrap 95% CI table (`phase6_bootstrap_results.csv`), bootstrap/calibration figures (`phase6_bootstrap_comparison.png`, `phase6_calibration_curves.png`), study methodology, and Cohort B2 bias documentation.

---

## 6. Datasets and Cohort Descriptions

All models were trained and evaluated on two independent, publicly available cross-sectional datasets. Raw CSV datasets are excluded from this deployment repository (`data/raw/` is listed in `.gitignore` to keep the deployment package lightweight and avoid bundling source data directly; dataset usage and redistribution remain subject to each original provider's terms):

| Cohort | Source Dataset | Raw Rows | Retained Rows | Target Definition | Positive Class (`1`) | Negative Class (`0`) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **Cohort A** | CDC BRFSS 2015 (`diabetes_012_health_indicators_BRFSS2015.csv`, 21 predictors) | `253,680` | `249,049` | Excluded `4,631` prediabetes (`Diabetes_012 == 1`) rows; kept `0` and mapped `2 -> 1` | `35,346` (`14.19%`) | `213,703` (`85.81%`) |
| **Cohort B1** | Diabetes Prediction Dataset (`diabetes_prediction_dataset.csv`, first 6 non-lab predictors) | `100,000` | `100,000` | Recorded binary `diabetes` flag (`0` / `1`) on identical held-out split as B2 | `8,500` (`8.50%`) | `91,500` (`91.50%`) |
| **Cohort B2** | Diabetes Prediction Dataset (all 8 predictors incl. `HbA1c_level`, `blood_glucose_level`) | `100,000` | `100,000` | Same `diabetes` target on identical rows; lab tests used for prediction only (never in graph) | `8,500` (`8.50%`) | `91,500` (`91.50%`) |

### Duplicate & Missing-Category Audit

Because repeated predictor profiles exist in both datasets, naive row-wise splitting would leak identical respondents between training and test folds:

- **Cohort A (`249,049` rows, 21 predictors):** `23,897` exact duplicate rows, `25,433` repeated predictor-profile rows across `223,616` distinct predictor profiles, including `1,536` conflicting predictor profiles (`5,116` rows).
- **Cohort B2 (`100,000` rows, 8 predictors):** `3,854` exact duplicate rows, `3,945` repeated predictor-profile rows across `96,055` distinct profiles (`91` conflicting profiles / `223` rows).
- **Cohort B1 (`100,000` rows, 6 non-lab predictors):** `27,328` exact duplicate rows, `28,192` repeated predictor-profile rows across `71,808` distinct profiles (`864` conflicting profiles / `16,401` rows).
- **Preserved Values:** Cohort B's `smoking_history == "No Info"` (`35.82%`), pediatric/infant ages (`< 1` year: `911` rows), and extreme BMI values (`< 15`: `1,476`; `> 60`: `115`) were retained rather than silently deleted.

---

## 7. Data Preprocessing and Model Development Overview

1. **Duplicate-Aware Grouped Splitting:**
   - Predictor profiles were hashed into group IDs (using all 21 predictors for Cohort A, and the **6 shared non-lab fields** for Cohort B so `B1` and `B2` evaluate identical held-out respondents).
   - **5-fold `StratifiedGroupKFold` (`shuffle=True`, `random_state=42`)** reserved Fold `4` once as the held-out test set:
     - **Cohort A:** `199,240` development rows (4 outer folds) / `49,809` held-out test rows (`44,718` distinct profile groups, `14.1922%` positive).
     - **Cohort B (`B1` & `B2`):** `79,999` development rows (4 outer folds) / `20,001` held-out test rows (`14,353` distinct profile groups, `8.4996%` positive).
   - Zero group overlap between development and test folds was verified programmatically.
2. **Leakage-Free Preprocessing (`src/preprocessing.py`):**
   - Hyperparameter tuning used **3 inner grouped folds** on the development split with transformers fitted strictly inside each inner training fold.
   - Numeric/binary imputation used training-fold medians (`SimpleImputer(strategy="median")`); continuous/ordinal scaling used training-fold `StandardScaler`.
   - Cohort B nominal categories (`gender`, `smoking_history`) used a custom `ExplicitUnknownOneHotEncoder` that maps unseen or missing values explicitly to `"Unknown"` instead of collapsing them to an all-zero vector.
   - Cohort A preserves ordered age bands (`Age` 1–13) and ordinal scales (`GenHlth` 1–5, `Education` 1–6, `Income` 1–8).
3. **Frozen Decision Cutoffs:**
   - Decision thresholds were frozen from pooled **out-of-fold development predictions** at target precision `0.35` (never tuned on held-out test data), yielding e.g. `0.183066` (`A Control`), `0.245877` (`B1 Control`), and `0.036202` (`B2 Control`).

---

## 8. Machine Learning Models and Graph Feature Methodology

### Model Families Evaluated (Phase 4 & Phase 5)

During Phase 4 model selection across Cohorts `A`, `B1`, and `B2`, five tabular families were benchmarked on identical grouped folds: Constant Prevalence baseline, Weighted KNN, Decision Tree, Random Forest (`n_estimators=300`), and **CatBoost** (`Logloss`, `lr=0.05`, early stopping on validation folds). CatBoost achieved the highest validation and held-out Test AP across all three configurations (`0.460374` on A, `0.324653` on B1, `0.879964` on B2 vs. Random Forest's `0.450640`, `0.317154`, and `0.868991`), so CatBoost was selected as the primary control model for Phase 5 graph experiments.

### Similarity Graph Construction (`src/graph_construction.py` & `src/graph_features.py`)

- **Strict Anti-Leakage Rules:** Graph reference indices (`NearestNeighbors`, Euclidean distance) contain **development/training rows only**; validation/test rows act strictly as query nodes; self-neighbors are removed from training queries; **target labels never enter graph features**.
- **Matching Features (Equal Weight `1.0` per output column):**
  - **Cohort A Graph (5 non-lab fields):** `BMI` (StandardScaler), `Age` (StandardScaler), `PhysActivity` (`0/1`), `HighBP` (`0/1`), `HighChol` (`0/1`).
  - **Cohort B Graph (5 non-lab fields shared by B1 and B2):** `age` (StandardScaler), `bmi` (StandardScaler), `hypertension` (`0/1`), `heart_disease` (`0/1`), `smoking_history` (explicit-unknown one-hot encoded). Laboratory values (`HbA1c_level`, `blood_glucose_level`) are **never** used to construct the Cohort B graph.
- **Neighborhood Sizes Tested:** $k \in \{5, 15, 30\}$ selected solely via 3-fold inner development AP (`k=15` for A 1-Hop, `k=30` for A 1&2-Hop, B1 1-Hop, B2 1-Hop, and B2 1&2-Hop; `k=5` for B1 1&2-Hop).
- **Extracted Graph Features (`3` graph features for 1-Hop; `6` graph features for 1&2-Hop):**
  - **1-Hop (`3` features):** `graph_1hop_mean_bmi`, `graph_1hop_htn_share`, `graph_1hop_mean_dist` over the $k$ nearest training neighbors.
  - **1&2-Hop (`6` features = 1-Hop + 2-Hop Union):** adds `graph_2hop_mean_bmi`, `graph_2hop_htn_share`, `graph_2hop_mean_dist` over the unique union $U_2(i) = \left(N_1(i) \cup \bigcup_{u \in N_1(i)} N_{\text{ref}}(u)\right) \setminus \{i\}$ (`24` / `27` total features on Cohort A, `9` / `12` on B1, `11` / `14` on B2).

---

## 9. Research Results and Model Comparison

All numbers below are verified directly against [`outputs/tables/phase6_final_comparison.csv`](outputs/tables/phase6_final_comparison.csv), [`outputs/tables/phase6_bootstrap_results.csv`](outputs/tables/phase6_bootstrap_results.csv), and [`models/dashboard/metadata.json`](models/dashboard/metadata.json).

### Held-Out Test Average Precision (AP) Summary

| Cohort | Test $N$ (Prevalence) | Control CatBoost | CatBoost + 1-Hop | CatBoost + 1&2-Hop |
| :--- | :---: | :---: | :---: | :---: |
| **Cohort A (BRFSS Survey)** | `49,809` (`14.19%`) | **`0.460374`** | `0.458403` | `0.459202` |
| **Cohort B1 (Clinical Non-Lab)** | `20,001` (`8.50%`) | **`0.324653`** | `0.324114` | `0.323229` |
| **Cohort B2 (Clinical With Labs)**\* | `20,001` (`8.50%`) | **`0.879964`** | `0.879419` | `0.879444` |

\* *Cohort B2 includes `HbA1c_level` and `blood_glucose_level`; see [Section 12](#12-detailed-explanation-of-the-b2-label-construction-limitation) regarding diagnostic label-construction bias.*

### Complete Held-Out Test Metrics & 1,000-Group Paired Bootstrap 95% CIs

| Cohort | Model | Selected Params | Cutoff | Test AP | $\Delta$AP vs. Control (95% Bootstrap CI) | CI Crosses 0? | Precision | Recall | Specificity | Brier | 10-Bin ECE | Runtime (s) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | CatBoost (Control) | `depth=6, lr=0.05, iters=297` | `0.183066` | `0.460374` | `0.0000` (Reference) | — | `0.348388` | `0.727826` | `0.774848` | `0.096080` | `0.003686` | `5.4439` |
| **A** | CatBoost + 1-Hop | `k=15, depth=6, lr=0.05, iters=348` | `0.184056` | `0.458403` | `-0.001971` (`[-0.003429, -0.000298]`) | **No** (harm) | `0.350529` | `0.726694` | `0.777305` | `0.096196` | `0.003136` | `25.9832` |
| **A** | CatBoost + 1&2-Hop | `k=30, depth=6, lr=0.05, iters=305` | `0.183350` | `0.459202` | `-0.001172` (`[-0.002890, +0.000666]`) | Yes | `0.348658` | `0.724148` | `0.776252` | `0.096124` | `0.003437` | `46.5363` |
| **B1** | CatBoost (Control) | `depth=4, lr=0.05, iters=275` | `0.245877` | `0.324653` | `0.0000` (Reference) | — | `0.352733` | `0.410000` | `0.930113` | `0.066250` | `0.002970` | `7.9508` |
| **B1** | CatBoost + 1-Hop | `k=30, depth=4, lr=0.05, iters=204` | `0.244117` | `0.324114` | `-0.000539` (`[-0.003477, +0.002725]`) | Yes | `0.354508` | `0.407059` | `0.931151` | `0.066234` | `0.003580` | `22.6299` |
| **B1** | CatBoost + 1&2-Hop | `k=5, depth=4, lr=0.05, iters=217` | `0.246270` | `0.323229` | `-0.001424` (`[-0.004476, +0.001759]`) | Yes | `0.355169` | `0.408235` | `0.931151` | `0.066265` | `0.003491` | `20.3704` |
| **B2** | CatBoost (Control) | `depth=4, lr=0.05, iters=298` | `0.036202` | `0.879964` | `0.0000` (Reference) | — | `0.346049` | `0.971176` | `0.829518` | `0.023624` | `0.002296` | `9.7118` |
| **B2** | CatBoost + 1-Hop | `k=30, depth=4, lr=0.05, iters=254` | `0.037058` | `0.879419` | `-0.000545` (`[-0.001450, +0.000393]`) | Yes | `0.348450` | `0.971765` | `0.831211` | `0.023681` | `0.002469` | `32.2053` |
| **B2** | CatBoost + 1&2-Hop | `k=30, depth=4, lr=0.05, iters=309` | `0.036535` | `0.879444` | `-0.000520` (`[-0.001421, +0.000467]`) | Yes | `0.347016` | `0.974706` | `0.829627` | `0.023694` | `0.002123` | `37.4183` |

*Bootstrap note: Cohort A resampled `44,718` profile groups (`49,809` rows); Cohorts B1 and B2 resampled `14,353` shared non-lab profile groups (`20,001` rows), `1,000` paired iterations with `seed=42`. In `phase6_bootstrap_results.csv`, Cohort A `1-Hop` exact unrounded observed $\Delta\text{AP}$ appears as `-0.001972` vs `-0.001971` in `phase6_final_comparison.csv` due to 6-decimal rounding.*

![1,000-Group Paired Bootstrap 95% CIs](outputs/figures/phase6_bootstrap_comparison.png)

![10-Quantile-Bin Calibration Curves](outputs/figures/phase6_calibration_curves.png)

---

## 10. Interpretation of Results

- **Primary Finding — No Meaningful Graph Improvement:** Across every evaluated cohort (`A`, `B1`, `B2`) and neighborhood depth (`1-Hop`, `1&2-Hop`), adding leakage-free non-lab similarity graph features **did not improve held-out Test Average Precision over CatBoost alone**.
- **Statistical Evidence:** Every observed point estimate for $\Delta\text{AP}$ was slightly negative (`-0.000520` to `-0.001971`). Five of the six 1,000-group paired bootstrap 95% confidence intervals crossed zero, while `Cohort A | CatBoost + 1-Hop` showed a statistically significant slight decrease (`[-0.003429, -0.000298]`).
- **Possible Interpretation (Not a Proven Mechanism):** One plausible interpretation is that because these non-label graph summaries (`mean BMI`, `hypertension share`, `mean neighbor distance`) are nonlinear aggregates of predictor variables already available directly to CatBoost on each individual record—without propagating target labels—they may provide largely redundant information or minor statistical variance rather than independent predictive signal. This remains an interpretation consistent with the observed results rather than a proven mechanism, while the added nearest-neighbor computation increased training and evaluation runtime from `5.44–9.71 s` to `20.37–46.54 s`.
- **Calibration:** Held-out 10-bin ECE values were low across all three control models (`0.003686` on A, `0.002970` on B1, `0.002296` on B2), reflecting aggregate probability calibration on the held-out dataset rather than individual prospective medical probability.

---

## 11. Important Limitations and Potential Sources of Bias

1. **Cross-Sectional Design (No Prospective Risk Prediction):** Both Cohort A and Cohort B capture attributes and diabetes status at a single snapshot in time. Models classify **recorded dataset labels**, not future disease incidence.
2. **Self-Reporting & Excluded Prediabetes Class (Cohort A):** CDC BRFSS 2015 is telephone-survey self-reported data (`BMI` is integer-rounded in the archive) subject to recall and healthcare-access bias. Furthermore, excluding `4,631` prediabetes rows (`Diabetes_012 == 1`) sharpens the binary boundary between `0` and `2`, meaning the model cannot classify prediabetes separately.
3. **Cohort B Provenance & Outlier Structure:** Primary clinical institution, collection period, and explicit unit documentation are incomplete in the public Kaggle source (`diabetes_prediction_dataset.csv`). Additionally, `35.82%` of `smoking_history` is `"No Info"`, `911` rows have ages under 1 year, and `1,476` rows have `BMI < 15` while `115` rows have `BMI > 60`.
4. **Scenario-Aggregation Assumptions for `"Not sure"` Inputs:** When multiple optional Cohort A fields are marked `"Not sure"`, scenario weights condition on observed `(Age tier, Sex tier, General Health tier)` strata under a **conditional independence assumption** across missing fields within that stratum. When total combinations exceed `64`, only `64` deterministic samples (`seed=42`) are evaluated, so min/max score ranges in those cases reflect the 64 sampled scenarios rather than every mathematically possible combination.
5. **Subgroup Error & Low-Prevalence Sensitivity:** Sensitivity (recall) varies substantially across age groups (e.g., lower recall in younger age bands with very few positive cases, where metrics have wide uncertainty).

---

## 12. Detailed Explanation of the B2 Label-Construction Limitation

In Cohort B, switching from **B1** (6 non-lab features: `Test AP = 0.324653`) to **B2** (adding `HbA1c_level` and `blood_glucose_level`: `Test AP = 0.879964`) produces a large apparent performance increase (`+0.5553 AP`).

An independent Phase 4 audit (also surfaced in the dashboard's **Research Findings & Evaluation** view, `app/components.py`, and [`outputs/tables/phase6_final_comparison.csv`](outputs/tables/phase6_final_comparison.csv)) established why this high score must **not** be interpreted as reliable future diabetes prediction:

- **Observed Dataset-Level Threshold Behavior:** Within the analyzed CSV (`diabetes_prediction_dataset.csv`), both `HbA1c_level` and `blood_glucose_level` exhibit only **18 discrete values** each and show **100% positive target boundaries** at `HbA1c_level >= 6.8` and `blood_glucose_level >= 220`.
- **Unverified Clinical Provenance vs. Label Construction:** Because the public Kaggle source does not document the originating clinical institution, collection workflow, or original unit validation, independent clinical provenance cannot be verified; however, the observed dataset-level boundaries align closely with glycemic diagnostic criteria ($\text{HbA1c} \ge 6.5\%$ and elevated blood glucose) and indicate rule-based or diagnostically co-determined target labels.
- **Diagnostic Circularity Safeguard:** Predicting the dataset's `diabetes` label from `HbA1c_level` and `blood_glucose_level` therefore reconstructs diagnostic thresholds closely tied to how the dataset label behaves rather than predicting future disease onset. Cohort B2 is retained strictly for methodological comparison and unit-validation demonstration, accompanied by prominent UI warnings explaining this limitation.

---

## 13. Application Architecture and Project Folder Structure

### Architecture Overview

1. **Input & Validation (`app/streamlit_app.py`, `app/validation.py`):** Captures Survey Mode (Cohort A + cm/kg BMI calculator + 11 optional `"Not sure"` fields) or Clinical Mode (`B1`/`B2`), enforcing training data-dictionary bounds and unit checks.
2. **Inference & Graph Lookup (`app/inference.py`, `app/cohort_a_priors.py`, `src/`):** Loads the nine frozen `.cbm` models, three `joblib` imputers, two `kd_tree` non-lab neighbor indices (`graph_nn_A.joblib`, `graph_nn_B.joblib`), and `metadata.json`. Computes graph summaries dynamically for `1-Hop` and `1&2-Hop` (and scenario-aggregated scores/SHAP when Cohort A optional answers are `"Not sure"`).
3. **Presentation (`app/components.py`):** Renders the plain-language result banner, active model identifier, Standard Control held-out benchmarks, diverging per-model TreeSHAP chart, 15-neighbor contextual profile table, shared non-diagnostic guidance, and five collapsible technical expanders.

### Repository Folder Structure (`diabetes-risk-prediction`)

```text
.
├── .gitignore                        # Excludes .venv/, __pycache__/, *.pyc, .env, data/raw/, *.log
├── .streamlit/
│   └── config.toml                   # Headless server config and white/navy theme
├── app/
│   ├── __init__.py
│   ├── cohort_a_priors.py            # Cohort A dev-only (N=199,240) conditional/marginal empirical priors
│   ├── components.py                 # Healthcare UI styling, result cards, SHAP plots, benchmarks, expanders
│   ├── inference.py                  # Artifact loader, Control/1-Hop/2-Hop inference, TreeSHAP & 15-NN lookup
│   ├── streamlit_app.py              # Entry point: navigation, Survey/Clinical forms, BMI calc, live model switch
│   └── validation.py                 # Cohort A/B1/B2 validation & height/weight BMI calculator helper
├── models/
│   └── dashboard/                    # Frozen deployment artifacts (~55.08 MB across 26 files)
│       ├── catboost_*.cbm            # 9 trained CatBoost models (A, B1, B2 x control, 1hop, 2hop)
│       ├── graph_*.joblib / *.npy    # Dev-only non-lab NN indices, scalers, and reference feature vectors
│       ├── graph_ref_nbrs_*.npz      # Precomputed training reference neighbor arrays for 2-hop lookup
│       ├── imputer_*.joblib          # Development-fitted median imputers (A, B1, B2)
│       └── metadata.json             # Frozen thresholds, feature schemas, hyperparameters & test metrics
├── outputs/
│   ├── figures/
│   │   ├── phase6_bootstrap_comparison.png
│   │   └── phase6_calibration_curves.png
│   └── tables/
│       ├── phase6_bootstrap_results.csv
│       └── phase6_final_comparison.csv
├── src/
│   ├── __init__.py
│   ├── graph_construction.py         # Non-lab graph feature lists & preprocessing builder
│   ├── graph_features.py             # 1-hop & 2-hop summary computation helpers
│   └── preprocessing.py              # Cohort schemas & ExplicitUnknownOneHotEncoder (for joblib unpickling)
├── README.md                         # This project documentation
└── requirements.txt                  # Exact pinned runtime dependencies
```

*(Note: Raw Kaggle CSV datasets, exploratory notebooks, training scripts, and full intermediate phase tables were excluded from this deployment branch/repository and kept in the local development workspace.)*

---

## 14. Technology Stack

Pinned runtime dependencies verified in [`requirements.txt`](requirements.txt):

| Component | Package / Version | Role in Application |
| :--- | :--- | :--- |
| **Runtime** | Python `3.13` | Language matching serialized `.joblib` / `.cbm` model artifacts |
| **Web UI** | `streamlit==1.68.0` | Multi-section interactive dashboard, sidebar model switching, forms |
| **Gradient Boosting & SHAP** | `catboost==1.2.10` | Frozen classifiers & exact TreeSHAP (`type="ShapValues"`) |
| **Preprocessing & Neighbors** | `scikit-learn==1.10.0` | Imputers, `StandardScaler`, `NearestNeighbors`, `ExplicitUnknownOneHotEncoder` |
| **Data & Numerics** | `pandas==3.1.2`, `numpy==2.5.5` | Tabular feature framing, scenario aggregation, neighbor vectors |
| **Visualization** | `matplotlib==3.11.2` | Diverging per-model SHAP bar charts |
| **Serialization** | `joblib==1.6.0` | Loading fitted imputer and similarity-graph artifacts |

---

## 15. Installation Instructions

1. **Clone this repository and switch to the active branch:**
   ```bash
   git clone https://github.com/karthikeyan200107m/diabetes-risk-prediction.git
   cd diabetes-risk-prediction
   git checkout ui/plain-language-results
   ```

2. **Create and activate a Python `3.13` virtual environment:**

   - **Windows (PowerShell):**
     ```powershell
     py -3.13 -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3.13 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install pinned dependencies:**
   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

---

## 16. Local Application Execution Instructions

Run Streamlit from the repository root (`diabetes-risk-prediction`):

```bash
python -m streamlit run app/streamlit_app.py
```

Open the local URL displayed in the terminal (by default `http://localhost:8501`). Cold start loads the frozen models and development neighbor indices once into `@st.cache_resource`.

---

## 17. Streamlit Community Cloud Deployment Instructions

This repository is structured for direct deployment on **Streamlit Community Cloud**:

1. Connect the GitHub repository `karthikeyan200107m/diabetes-risk-prediction` and choose branch **`ui/plain-language-results`** (or `main` once merged).
2. Set **Main file path** to:
   ```text
   app/streamlit_app.py
   ```
3. Under **Advanced settings**, select **Python `3.13`** to match the pinned binary dependencies in `requirements.txt` (`catboost==1.2.10`, `scikit-learn==1.10.0`, `numpy==2.5.5`, `pandas==3.1.2`) and avoid pickle version mismatch warnings.
4. No Streamlit Secrets, API keys, `.env` files, or Git LFS are required: `models/dashboard/` totals ~`55.08 MB` (`57,750,404` bytes), with the largest single artifact (`graph_nn_A.joblib`) at ~`13.80 MB` (`14,466,983` bytes), under GitHub's `100 MB` file limit.

---

## 18. How to Use the Application

1. **Choose a Mode in the Sidebar:** Select `Survey Mode (Cohort A)`, `Clinical Mode (Cohort B1 & B2)`, `Research Findings & Evaluation`, or `About the Project`.
2. **Optional Survey Mode Helpers:**
   - Load a fictional preset (`Test A`, `Test B`, `Test C`) to test low-score, high-score, and near-cutoff behavior, or overwrite inputs manually.
   - Open **"Need help finding your BMI? Calculate it from height (cm) and weight (kg)"** to calculate BMI from metric height/weight and click **"Use calculated BMI in form"**.
   - Select **"Not sure"** on any of the 11 optional survey questions to view empirical scenario aggregation and cutoff-sensitivity uncertainty.
3. **Submit and Inspect Explanations:**
   - Click **"Show my profile's research result"** to view the plain-language similarity banner, active model label, Standard Control research benchmark cards, diverging top-5 SHAP explanation plot, 15-neighbor contextual summary, and non-diagnostic health guidance.
   - Switch between **Standard**, **Graph (1-Hop)**, and **Extended Graph (1&2-Hop)** in the sidebar's **Advanced Research Settings** to dynamically update the prediction, score, SHAP chart, and graph-feature details while keeping shared guidance once per page.
4. **Explore Research Details:** Expand `"How was this result calculated?"` (sidebar) and `"Advanced research details: model comparison and technical inputs"` to inspect exact scores, frozen cutoffs, scenario counts, 3-pathway comparison tables, and graph-derived inputs.

---

## 19. Research Reproducibility and Available Artifacts

- **What Is Included for Inference & Evaluation Verification:**
  - All 9 serialized CatBoost models (`models/dashboard/catboost_*.cbm`)
  - Development-fitted imputers, non-lab graph preprocessors, $k$-NN indices, reference BMI/hypertension vectors, and 2-hop reference neighbor arrays (`models/dashboard/`)
  - Complete frozen threshold, feature-order, hyperparameter, and held-out metric registry (`models/dashboard/metadata.json`)
  - Final Phase 6 comparison and 1,000-group paired bootstrap result tables (`outputs/tables/phase6_final_comparison.csv`, `outputs/tables/phase6_bootstrap_results.csv`) and visualizations (`outputs/figures/`)
  - Cohort A empirical prior tables derived solely from the development split (`app/cohort_a_priors.py`)
- **What Is Not Packaged Here (External Research Workspace Only):**
  - Raw source CSVs (`diabetes_012_health_indicators_BRFSS2015.csv`, `diabetes_prediction_dataset.csv`) are excluded via `.gitignore` (`data/raw/`).
  - Full model-training notebooks, Phase 2–6 training scripts, inner-fold preprocessors, and subgroup/confusion CSVs are part of the parent research workspace rather than this lightweight deployment repository. Therefore, this repository reproduces **exact frozen inference, graph feature extraction, SHAP attribution, and reported Phase 6 summary tables**, whereas full end-to-end model retraining requires the raw datasets and upstream training pipeline.

---

## 20. Future Improvements

- **Prospective Longitudinal Cohorts:** Evaluate temporal incidence prediction on multi-year follow-up health cohorts instead of cross-sectional snapshots.
- **Independent External Clinical Validation:** Validate models across multi-center hospital EHR cohorts with verified laboratory units and documented inclusion criteria.
- **Joint Probabilistic Missing-Data Modelling:** Replace the stratum-conditional independence assumption in `"Not sure"` scenario generation with learned joint multivariate imputers or copula sampling when multiple survey items are unobserved.
- **Subgroup Calibration & Recalibration Audits:** Assess age- and sex-stratified calibration curves before any downstream research deployment.

---

## 21. Acknowledgements and References

- **Cohort A Survey Data:** Centers for Disease Control and Prevention (CDC). *Behavioral Risk Factor Surveillance System (BRFSS) 2015 Codebook Report*; processed Kaggle archive by Alex Teboul (*Diabetes Health Indicators Dataset*, derived from CDC BRFSS 2015) and UCI Machine Learning Repository ID 891 (`doi:10.24432/C53919`).
- **Cohort B Clinical Data *(Primary Clinical Provenance Unverified)*:** *Diabetes Prediction Dataset* (`diabetes_prediction_dataset.csv`, Kaggle contributor `iammustafatz`). Primary institution, collection years, and original unit definitions are not verified on the public source page, and empirical distributions indicate rule-based/threshold-constructed labels.
- **CatBoost Algorithm:** Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). *CatBoost: unbiased boosting with categorical features*. NeurIPS 2018 (`arXiv:1706.09516`).
- **Scikit-learn:** Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. *Journal of Machine Learning Research*, 12, 2825–2830.
- **Precision–Recall Evaluation under Imbalance:** Saito, T., & Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*. *PLOS ONE*, 10(3), e0118432 (`doi:10.1371/journal.pone.0118432`).
- **Reporting Guidance:** Collins, G. S., et al. (2024). *TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods*. *BMJ*, 385, e078378 (`doi:10.1136/bmj-2023-078378`).
- **Public Diabetes Educational Resources Referenced in Dashboard:**
  - National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK): [Diabetes Tests & Diagnosis](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis)
  - Centers for Disease Control and Prevention (CDC): [Diabetes Basics](https://www.cdc.gov/diabetes/about/)
