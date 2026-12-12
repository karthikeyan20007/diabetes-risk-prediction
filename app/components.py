"""Redesigned Streamlit UI components aligned with Phase 8 specifications."""

from pathlib import Path
import textwrap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


ECE_DEFINITION = (
    "Expected Calibration Error (ECE) measures the average difference between predicted scores "
    "and observed positive rates across prediction-score bins, weighted by the number of "
    "observations in each bin. The reported experiment uses 10 bins."
)


def inject_custom_css() -> None:
    """Apply clean, mobile-friendly healthcare styling."""
    st.markdown(
        """
        <style>
        .main-header {
            background: linear-gradient(135deg, #0f4c5c 0%, #1b6b7a 100%);
            color: #ffffff;
            padding: 1.35rem 1.7rem;
            border-radius: 12px;
            margin-bottom: 1rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.65rem;
            color: #ffffff;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            color: #e2f1f4;
            font-size: 0.96rem;
        }
        .disclaimer-box {
            background-color: #fff8e6;
            border-left: 5px solid #d97706;
            padding: 0.9rem 1.1rem;
            border-radius: 8px;
            margin-bottom: 1rem;
            color: #3f2e09;
            font-size: 0.93rem;
        }
        .result-banner-pos {
            background-color: #fef2f2;
            border-left: 6px solid #dc2626;
            padding: 1rem 1.2rem;
            border-radius: 8px;
            color: #7f1d1d;
            margin: 0.6rem 0 1rem 0;
        }
        .result-banner-neg {
            background-color: #ecfdf5;
            border-left: 6px solid #059669;
            padding: 1rem 1.2rem;
            border-radius: 8px;
            color: #064e3b;
            margin: 0.6rem 0 1rem 0;
        }
        .neighbor-box {
            background-color: #eef7f9;
            border-left: 5px solid #0f4c5c;
            padding: 0.95rem 1.15rem;
            border-radius: 8px;
            margin-top: 0.8rem;
            color: #102a30;
            font-size: 0.94rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render top project banner."""
    st.markdown(
        """
        <div class="main-header">
            <h1>Diabetes Risk Prediction &amp; Graph Analysis Explorer</h1>
            <p>Educational Classification Estimate &bull; Cross-Sectional Survey (BRFSS 2015) &amp; Clinical Profiles</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_medical_disclaimer() -> None:
    """Render prominent non-diagnostic educational disclaimer."""
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Educational Classification Prototype — Not a Medical Diagnosis:</strong>
            This application outputs an educational classification estimate for a diabetes label recorded in
            cross-sectional research datasets at one point in time. It does <strong>not</strong> diagnose diabetes,
            does <strong>not</strong> tell you whether you have diabetes, does <strong>not</strong> predict future
            diabetes incidence, and does <strong>not</strong> replace laboratory testing or clinical evaluation.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_pattern_label(config_name: str, above_cutoff: bool) -> str:
    """Return clear human-readable cutoff pattern label (Task 2)."""
    if config_name == "A":
        return (
            "ABOVE CUTOFF – POSITIVE SURVEY-LABEL PATTERN"
            if above_cutoff
            else "BELOW CUTOFF – NEGATIVE SURVEY-LABEL PATTERN"
        )
    return (
        "ABOVE CUTOFF – POSITIVE CLINICAL-LABEL PATTERN"
        if above_cutoff
        else "BELOW CUTOFF – NEGATIVE CLINICAL-LABEL PATTERN"
    )


def render_prediction_results(
    result: dict,
    user_bmi: float,
    user_htn: int,
    warnings: list[str],
    branch_comparison_rows: list[dict] | None = None,
) -> None:
    """Display redesigned prediction, held-out performance, SHAP, and neighbor panels."""
    for w in warnings:
        st.warning(w)

    cfg = result["dataset_config"]
    pattern_label = _format_pattern_label(cfg, result["above_cutoff"])

    # --- SECTION 1: PREDICTION RESULT (TASK 2) ---
    st.subheader("1. Individual Profile Prediction Result")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Score", f"{result['model_score']:.4f}")
    c2.metric("Frozen Decision Cutoff", f"{result['frozen_threshold']:.4f}")
    c3.metric("Model Configuration", result["graph_mode"])
    c4.metric("Dataset Mode", f"Cohort {cfg}")

    banner_cls = "result-banner-pos" if result["above_cutoff"] else "result-banner-neg"
    cmp_word = ">=" if result["above_cutoff"] else "<"
    st.markdown(
        f"""
        <div class="{banner_cls}">
            <div style="font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.04em;">
                Active Model: <strong>{result['model_name']}</strong>
            </div>
            <div style="font-size: 1.2rem; font-weight: 700; margin-top: 0.25rem;">
                {pattern_label}
            </div>
            <div style="font-size: 0.92rem; margin-top: 0.25rem;">
                Score <code>{result['model_score']:.4f}</code> {cmp_word}
                Frozen Cutoff <code>{result['frozen_threshold']:.4f}</code>
                (binary Class {result['predicted_class']} pattern).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result["near_threshold"]:
        st.warning(
            f"**Near-Cutoff Sensitivity Notice:** Your model score (`{result['model_score']:.4f}`) is within "
            f"`0.05` of the frozen cutoff (`{result['frozen_threshold']:.4f}`). Small changes in one or two inputs "
            "can move the prediction across the cutoff even though the underlying score changes slightly."
        )

    with st.expander("About Binary Survey/Dataset Labels vs. Medical Diagnosis"):
        if cfg == "A":
            st.markdown(
                """
                - **Class 0 (`BELOW CUTOFF – NEGATIVE SURVEY-LABEL PATTERN`):** Corresponds to the negative binary survey label (`No diabetes`).
                - **Class 1 (`ABOVE CUTOFF – POSITIVE SURVEY-LABEL PATTERN`):** Corresponds to the positive binary survey label.
                - **BRFSS Target Remapping:** The original CDC BRFSS 2015 `Diabetes_012` variable used `0 = No diabetes`, `1 = Prediabetes` (`4,631` records excluded from binary modeling), and `2 = Diabetes` (remapped to binary `Class 1`).
                - **Not a Diagnosis:** This estimates alignment with a **survey-recorded label**, not a clinical diagnosis.
                """
            )
        else:
            st.markdown(
                """
                - **Class 0 / Class 1:** Binary recorded labels (`0 = negative`, `1 = positive`) in the cross-sectional Kaggle clinical dataset.
                - **Not a Diagnosis:** This estimates alignment with a **dataset-recorded label**, not a clinical diagnosis or future diabetes risk.
                """
            )

    if branch_comparison_rows:
        with st.expander("Dual-Branch Architecture View: Control vs. Graph-Enhanced CatBoost on This Profile"):
            st.caption(
                "Both pathways process the same preprocessed input independently: the Control CatBoost branch "
                "(individual features only) and the Graph CatBoost branch (individual + 1-hop / 2-hop dev-graph summaries)."
            )
            st.dataframe(pd.DataFrame(branch_comparison_rows), width="stretch", hide_index=True)

    if result["graph_features_used"] is not None:
        st.markdown("##### Graph-Derived Input Features Passed to Selected Graph CatBoost Model")
        gf_df = pd.DataFrame(
            [{"Graph Input Feature": k, "Computed Value": round(v, 6)} for k, v in result["graph_features_used"].items()]
        )
        st.dataframe(gf_df, width="stretch", hide_index=True)

    # --- SECTION 2: MODEL PERFORMANCE – HELD-OUT TEST DATA (TASK 3 & TASK 4) ---
    st.subheader("2. MODEL PERFORMANCE – HELD-OUT TEST DATA")
    hm = result["heldout_metrics"]
    st.caption(
        f"**Individual Prediction vs. Test Evaluation:** Your score above (`{result['model_score']:.4f}`) is the model "
        f"output for **one profile**. The metrics below summarize **`{result['model_name']}`** evaluated once across "
        f"the held-out Cohort `{cfg}` test set (`N = {hm['test_N']:,}`, prevalence `{hm['test_pos_pct']:.2f}%`)."
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Average Precision (AP)", f"{hm['test_ap']:.4f}")
    m2.metric("Brier Score", f"{hm['brier_score']:.4f}")
    m3.metric("10-Bin ECE", f"{hm['ece_10bin']:.4f}")
    m4.metric("Recall @ Cutoff", f"{hm['recall']:.4f}")
    m5.metric("Precision @ Cutoff", f"{hm['precision']:.4f}")

    st.info(f"**Calibration Definition:** {ECE_DEFINITION}")

    # --- SECTION 3: SHAP EXPLANATION (TASK 6) ---
    st.subheader("3. Profile Feature Explanation (TreeSHAP)")
    st.caption(
        f"Computed directly from the active **`{result['model_name']}`** model. "
        "Positive values pushed this profile's log-odds score higher; negative values pulled it lower."
    )

    factors_df = pd.DataFrame(result["top_factors"])
    pos_df = factors_df[factors_df["shap_log_odds"] > 0].sort_values("shap_log_odds", ascending=True)
    neg_df = factors_df[factors_df["shap_log_odds"] <= 0].sort_values("shap_log_odds", ascending=True)
    ordered_df = pd.concat([neg_df, pos_df], axis=0)

    fig, ax = plt.subplots(figsize=(9.0, 4.3))
    wrapped_labels = [
        textwrap.fill(f"{r['display_name']} ({r['input_value']})", width=30)
        for _, r in ordered_df.iterrows()
    ]
    vals = ordered_df["shap_log_odds"].to_numpy()
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in vals]

    bars = ax.barh(wrapped_labels, vals, color=colors, edgecolor="#1f2937", linewidth=0.6)
    ax.axvline(0.0, color="#111827", linewidth=1.1, linestyle="--")

    x_pad = max(0.08, np.max(np.abs(vals)) * 0.22)
    ax.set_xlim(min(0.0, vals.min()) - x_pad, max(0.0, vals.max()) + x_pad)
    for bar, v in zip(bars, vals):
        ha = "left" if v >= 0 else "right"
        offset = x_pad * 0.08 if v >= 0 else -x_pad * 0.08
        ax.text(
            v + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:+.4f}",
            va="center",
            ha=ha,
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlabel("SHAP Contribution (Log-Odds) — Blue: Pushed Lower (-) | Red: Pushed Higher (+)", fontsize=9.5)
    ax.set_title(
        f"Top 5 Contributing Features — {result['graph_mode']} (Cohort {cfg})",
        fontsize=11,
        fontweight="bold",
    )
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    col_pos, col_neg = st.columns(2)
    with col_pos:
        st.markdown("**Factors Pushing Prediction Higher (+)**")
        if len(pos_df) == 0:
            st.caption("None among the top 5 factors.")
        else:
            for _, r in pos_df.iloc[::-1].iterrows():
                st.write(f"- **{r['display_name']}** (`{r['input_value']}`): `{r['shap_log_odds']:+.4f}`")
    with col_neg:
        st.markdown("**Factors Pushing Prediction Lower (-)**")
        if len(neg_df) == 0:
            st.caption("None among the top 5 factors.")
        else:
            for _, r in neg_df.iterrows():
                st.write(f"- **{r['display_name']}** (`{r['input_value']}`): `{r['shap_log_odds']:+.4f}`")

    with st.expander("Technical Details: Exact Signed Log-Odds SHAP Values (All Features)"):
        all_shap_df = pd.DataFrame(result["all_shap_factors"])[
            ["display_name", "feature", "input_value", "shap_log_odds", "direction"]
        ].rename(
            columns={
                "display_name": "Feature",
                "feature": "Column",
                "input_value": "Model Input Value",
                "shap_log_odds": "SHAP (Log-Odds)",
                "direction": "Effect",
            }
        )
        all_shap_df["Model Input Value"] = all_shap_df["Model Input Value"].astype(str)
        st.dataframe(all_shap_df, width="stretch", hide_index=True)

    # --- SECTION 4: SIMILAR PROFILE PANEL (TASK 5) ---
    st.subheader("4. Contextual Similar Development Profiles (15-Neighbor Demonstration)")
    nb = result["neighbor_summary"]
    dist_str = f"{nb['neighbor_mean_dist']:.6f}"

    s1, s2, s3 = st.columns(3)
    s1.metric("Retrieved Similar Profiles", f"{nb['n_similar_profiles']}")
    s2.metric("Mean Scaled Euclidean Distance", dist_str)
    s3.metric("Neighbor Avg BMI", f"{nb['neighbor_avg_bmi']:.2f} kg/m²")

    compare_tbl = pd.DataFrame(
        [
            {
                "Characteristic": "Body Mass Index (BMI, kg/m²)",
                "Your Entered Profile": f"{user_bmi:.2f}",
                f"{nb['n_similar_profiles']}-Neighbor Development Average": f"{nb['neighbor_avg_bmi']:.2f}",
            },
            {
                "Characteristic": "High Blood Pressure / Hypertension History",
                "Your Entered Profile": "Yes (1)" if user_htn == 1 else "No (0)",
                f"{nb['n_similar_profiles']}-Neighbor Development Average": f"{nb['neighbor_htn_pct']:.1f}% reporting Yes",
            },
        ]
    )
    st.dataframe(compare_tbl, width="stretch", hide_index=True)

    model_effect_note = (
        "<strong>Model Isolation Note:</strong> Because <strong>Control CatBoost</strong> is selected, "
        "this 15-neighbor contextual panel is descriptive only and does <strong>not</strong> affect the Control model's prediction."
        if result["model_key"] == "control"
        else f"<strong>Graph Model Distinction:</strong> Your selected <strong>{result['graph_mode']}</strong> model "
        f"uses <code>k = {result['k']}</code> graph-derived input features (shown in Section 1), whereas this contextual "
        f"panel always summarizes the 15-neighbor demonstration for interpretability."
    )

    zero_dist_note = (
        f" A displayed distance of <code>{dist_str}</code> indicates an <strong>exact match</strong> on all matching features "
        "with those 15 development profiles."
        if nb["exact_match_zero_dist"]
        else " A displayed distance of <code>0.000000</code> indicates an exact match on the matching features."
    )

    st.markdown(
        f"""
        <div class="neighbor-box">
            <strong>Matching Methodology:</strong> {nb['distance_metric']}.<br/>
            <strong>Exact Matching Fields:</strong> <code>{', '.join(nb['matching_fields'])}</code>.<br/>
            {model_effect_note}{zero_dist_note} Individual development records are never exposed.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_educational_guidance(result: dict) -> None:
    """Render medically responsible educational guidance (Task 7)."""
    st.subheader("5. Educational Guidance & Public Health Resources")
    pattern_desc = (
        "above the frozen cutoff (positive dataset-label pattern)"
        if result["above_cutoff"]
        else "below the frozen cutoff (negative dataset-label pattern)"
    )
    hm = result["heldout_metrics"]
    st.write(
        f"Your profile's model score (`{result['model_score']:.4f}`) falls **{pattern_desc}** for this "
        f"dataset's recorded label. Because 10-bin calibration analysis on the held-out test set showed low "
        f"Expected Calibration Error (`ECE = {hm['ece_10bin']:.4f}`), the continuous score aligns closely with "
        "the dataset's observed recorded-label frequencies across score bins—but it remains a **statistical "
        "dataset pattern, not a medical diagnosis** and does not tell you whether you have diabetes."
    )
    st.write(
        "Clinical diagnosis of diabetes or prediabetes requires standardized laboratory testing (such as fasting "
        "plasma glucose, oral glucose tolerance testing, or HbA1c) interpreted by a qualified healthcare professional."
    )
    st.markdown(
        "- **NIDDK (National Institute of Diabetes and Digestive and Kidney Diseases):** "
        "[Diabetes Tests & Diagnosis](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis)\n"
        "- **CDC (Centers for Disease Control and Prevention):** "
        "[Diabetes Basics & Prevention Overview](https://www.cdc.gov/diabetes/about/)"
    )
    st.caption(
        "This educational tool does not provide medication instructions, treatment plans, or individualized medical advice."
    )


def render_research_findings(project_root: Path) -> None:
    """Display verified Phase 4-6 results honestly, including null graph gain & B2 bias."""
    st.header("Research Findings & Statistical Evaluation (Phases 4–6)")

    st.info(
        "**Main Research Conclusion:** Similarity graph features (1-hop and 1&2-hop non-lab neighborhood "
        "summaries) **did not demonstrate a statistically meaningful improvement over CatBoost alone** "
        "across the evaluated configurations. Five of the six 1,000-group bootstrap 95% confidence intervals "
        "cross zero, and `Cohort A | CatBoost + 1-Hop` was slightly negative (`-0.0020`, 95% CI "
        "`[-0.0034, -0.0003]`), while increasing total runtime (`20.4–46.5s` vs `5.4–9.7s`)."
    )

    st.warning(
        "**Cohort B2 Diagnostic Circularity Warning:** In Cohort B2, adding `HbA1c_level` and "
        "`blood_glucose_level` raises CatBoost Test AP from `0.3247` (`B1`) to `0.8800` (`B2`). "
        "Audit inspection on Cohort B development data showed 100% deterministic threshold boundaries "
        "(`HbA1c >= 6.8` → `100%` positive; `blood_glucose_level >= 220` → `100%` positive), reflecting "
        "rule-based/diagnostic label-construction bias in a cross-sectional dataset—not longitudinal "
        "future-diabetes prediction."
    )

    table_dir = project_root / "outputs" / "tables"
    fig_dir = project_root / "outputs" / "figures"

    final_tbl = pd.read_csv(table_dir / "phase6_final_comparison.csv")
    boot_tbl = pd.read_csv(table_dir / "phase6_bootstrap_results.csv")

    st.subheader("Master Held-Out Test Comparison (A, B1, B2)")
    st.dataframe(final_tbl, width="stretch")

    st.subheader("1,000-Group Paired Bootstrap 95% Confidence Intervals")
    st.dataframe(boot_tbl, width="stretch")

    col_left, col_right = st.columns(2)
    with col_left:
        st.image(
            str(fig_dir / "phase6_bootstrap_comparison.png"),
            caption="1,000-Group Paired Bootstrap 95% CIs for ΔAP",
            width="stretch",
        )
    with col_right:
        st.image(
            str(fig_dir / "phase6_calibration_curves.png"),
            caption="10-Quantile-Bin Probability Calibration on Held-Out Test",
            width="stretch",
        )


def render_about_page() -> None:
    """Display project abstract, cohort details, methodology, and limitations."""
    st.header("About This Project")
    st.markdown(
        """
        ### Research Question
        *When two people have similar health profiles, can summaries of their surrounding neighborhood in a
        similarity graph help a classifier (CatBoost) classify recorded diabetes status more accurately?*

        ### Deployed Model Configurations (`A`, `B1`, `B2`)
        All three model families from the research study are exported and validated:
        1. **Control CatBoost:** Individual profile features only (primary top-AP benchmark).
        2. **One-Hop Graph CatBoost:** Individual features plus 1-hop development-neighbor summaries.
        3. **One-Hop + Two-Hop Graph CatBoost:** Individual features plus 1-hop and 2-hop union summaries.

        ### Two Independent Cross-Sectional Cohorts
        - **Cohort A — CDC BRFSS 2015 Survey (`249,049` eligible rows):** Excluded `4,631` prediabetes (`1`) rows,
          kept `0` (`213,703`) and remapped `2` to binary `Class 1` (`35,346`).
        - **Cohort B — Clinical Dataset (`100,000` rows):** Evaluated on identical held-out respondents in
          **B1** (6 non-lab features) and **B2** (all 8 features including `HbA1c_level` and `blood_glucose_level`).

        ### Methodological Safeguards
        - **Duplicate-Aware Splitting:** Hashed predictor profiles grouped via 5-fold `StratifiedGroupKFold` (`seed=42`).
        - **Zero Leakage:** Per-fold preprocessing and training-only non-lab similarity graphs.
        - **Threshold Policy:** Target precision `0.35` frozen on pooled out-of-fold development predictions (`0.1831` for A Control).
        """
    )
