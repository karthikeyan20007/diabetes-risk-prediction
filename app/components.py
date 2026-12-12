"""Reusable Streamlit UI components for the Phase 7 guidance dashboard."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


def inject_custom_css() -> None:
    """Apply clean healthcare-themed styling to the Streamlit interface."""
    st.markdown(
        """
        <style>
        .main-header {
            background: linear-gradient(135deg, #0f4c5c 0%, #1b6b7a 100%);
            color: #ffffff;
            padding: 1.4rem 1.8rem;
            border-radius: 12px;
            margin-bottom: 1.2rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.75rem;
            color: #ffffff;
        }
        .main-header p {
            margin: 0.4rem 0 0 0;
            color: #e2f1f4;
            font-size: 0.98rem;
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
            <h1>Diabetes Classification &amp; Graph Analysis Explorer</h1>
            <p>Educational Classification Estimate &bull; Cross-Sectional Survey (BRFSS 2015) &amp; Clinical Profiles</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_medical_disclaimer() -> None:
    """Render prominent medical safety & cross-sectional framing disclaimer."""
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Educational Tool Only — Not a Medical Diagnosis:</strong>
            This score is an <em>educational classification estimate</em> for the diabetes label recorded in
            cross-sectional datasets at one point in time. It does <strong>not</strong> diagnose diabetes,
            does <strong>not</strong> predict future diabetes onset, and does <strong>not</strong> replace
            clinical laboratory testing or advice from a qualified healthcare professional.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_results(
    result: dict,
    user_bmi: float,
    user_htn: int,
    warnings: list[str],
) -> None:
    """Display prediction score, frozen threshold, SHAP factors, and neighbor summary."""
    for w in warnings:
        st.warning(w)

    pred_label = (
        "Above Frozen Threshold (Class 1 — Positive Recorded-Label Pattern)"
        if result["predicted_class"] == 1
        else "Below Frozen Threshold (Class 0 — Negative Recorded-Label Pattern)"
    )

    st.subheader("1. Model Classification Estimate")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model Score", f"{result['model_score']:.4f}")
    col2.metric("Frozen Threshold", f"{result['frozen_threshold']:.4f}")
    col3.metric("Predicted Class", f"Class {result['predicted_class']}")
    col4.metric("Test AP (Reference)", f"{result['test_ap']:.4f}")

    if result["predicted_class"] == 1:
        st.info(f"**Classification Output:** {pred_label}")
    else:
        st.success(f"**Classification Output:** {pred_label}")

    if result["near_threshold"]:
        st.warning(
            f"**Near-Threshold Sensitivity Notice:** Your model score (`{result['model_score']:.4f}`) "
            f"is within `0.05` of the frozen decision threshold (`{result['frozen_threshold']:.4f}`). "
            "Small changes in one or two profile inputs could flip the binary class label, even though "
            "the underlying continuous score barely changes."
        )

    st.caption(
        f"**Model:** {result['model_name']} | **Dataset Config:** `{result['dataset_config']}` | "
        f"**Calibration (Held-Out Test):** Brier = `{result['brier_score']:.4f}`, "
        f"10-bin ECE = `{result['ece_10bin']:.4f}` (mean predicted probability aligns closely with dataset prevalence). "
        "Note: This score reflects dataset associations for the recorded label, not an individual's future medical risk."
    )

    st.subheader("2. Profile Characteristics Associated with This Model Score")
    st.caption(
        "The chart below shows the top TreeSHAP log-odds contributions for this specific input profile. "
        "Positive values pushed the model score higher; negative values pulled it lower. "
        "These reflect learned dataset associations, not causal effects."
    )

    factors_df = pd.DataFrame(result["top_factors"])
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    plot_df = factors_df.iloc[::-1]
    colors = ["#e45756" if v > 0 else "#4c78a8" for v in plot_df["shap_log_odds"]]
    labels = [f"{r['display_name']} = {r['input_value']}" for _, r in plot_df.iterrows()]
    ax.barh(labels, plot_df["shap_log_odds"], color=colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0.0, color="#333333", linewidth=1.0, linestyle="--")
    ax.set_xlabel("SHAP Contribution to Log-Odds Score")
    ax.set_title("Top 5 Associated Profile Factors (Single-Profile Explanation)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("3. Aggregated Context from Similar Development Profiles")
    nb = result["neighbor_summary"]
    c_a, c_b, c_c = st.columns(3)
    c_a.metric("Similar Profiles Considered", f"{nb['n_similar_profiles']}")
    c_b.metric("Avg BMI of Similar Profiles", f"{nb['neighbor_avg_bmi']:.1f} kg/m²", delta=f"You: {user_bmi:.1f}")
    c_c.metric(
        "Reporting Hypertension History",
        f"{nb['neighbor_htn_pct']:.1f}%",
        delta="You: Yes" if user_htn == 1 else "You: No",
    )

    st.markdown(
        f"""
        <div class="neighbor-box">
            Your profile was compared with <strong>{nb['n_similar_profiles']} development-set profiles</strong>
            that shared similar non-laboratory health characteristics (mean scaled distance:
            <code>{nb['neighbor_mean_dist']:.3f}</code>). Their average BMI
            (<code>{nb['neighbor_avg_bmi']:.1f} kg/m²</code>) and reported hypertension share
            (<code>{nb['neighbor_htn_pct']:.1f}%</code>) are shown strictly as <strong>aggregated descriptive
            context</strong>—individual records are never exposed, and neighborhood averages are not medical
            recommendations.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_educational_guidance() -> None:
    """Render responsible educational resources without individualized medical advice."""
    st.subheader("4. Public Diabetes Education Resources")
    st.write(
        "For evidence-based information on how clinicians evaluate blood glucose, HbA1c, and diabetes "
        "screening—and to discuss any personal measurements—please consult a healthcare professional and "
        "review these public educational resources:"
    )
    st.markdown(
        "- **NIDDK (National Institute of Diabetes and Digestive and Kidney Diseases):** "
        "[Diabetes Tests & Diagnosis](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis)\n"
        "- **CDC (Centers for Disease Control and Prevention):** "
        "[Diabetes Basics & Prevention Overview](https://www.cdc.gov/diabetes/about/)"
    )
    st.caption(
        "This educational application does not recommend medications, dosages, or individualized treatment plans."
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

        ### Two Independent Cross-Sectional Cohorts
        - **Cohort A — CDC BRFSS 2015 Survey (`249,049` eligible rows):** Keep `Diabetes_012` classes `0`
          (`213,703`) and `2` mapped to `1` (`35,346`), documenting exclusion of `4,631` prediabetes (`1`) rows.
        - **Cohort B — Clinical Diabetes Prediction Dataset (`100,000` rows):** Evaluated on identical
          held-out respondents in two modes: **B1** (6 non-lab features) and **B2** (all 8 features including
          `HbA1c_level` and `blood_glucose_level`).

        ### Methodological Safeguards
        - **Duplicate-Aware Splitting:** Hashed predictor profiles grouped via 5-fold `StratifiedGroupKFold`
          (`seed=42`) so identical profiles never cross train/validation/test boundaries.
        - **Zero Leakage:** Per-fold preprocessing and training-only non-lab similarity graphs; held-out
          test fold (`outer_fold == 4`) locked until final evaluation.
        - **Threshold Policy:** Target precision `0.35` frozen on pooled out-of-fold development predictions.

        ### Key Limitations
        1. Cross-sectional data only—scores do not predict future diabetes incidence.
        2. Cohort A relies on unweighted self-reported survey answers.
        3. Cohort B exhibits synthetic/diagnostic label-construction cutoffs on lab variables (`HbA1c_level`, `blood_glucose_level`).
        4. Predictor-only similarity graphs add computation without improving AP over CatBoost alone.
        """
    )
