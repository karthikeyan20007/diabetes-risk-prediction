"""Phase 1 Healthcare Design System & UI components for Streamlit."""

import html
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
    """Apply unified white, deep-navy, and subtle-blue healthcare UI styling."""
    st.markdown(
        """
        <style>
        /* --- Typography & Global Canvas --- */
        html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
            font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, "Roboto", sans-serif;
            color: #0F172A;
        }
        [data-testid="stAppViewContainer"] {
            background-color: #FFFFFF;
        }
        [data-testid="stMainBlockContainer"].block-container {
            max-width: 1200px;
            padding-top: 4.25rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            color: #0B2545;
            letter-spacing: -0.015em;
        }

        /* --- Sidebar Navigation & Brand --- */
        [data-testid="stSidebar"] {
            background-color: #F8FAFC;
            border-right: 1px solid #E2E8F0;
        }
        @media (min-width: 769px) {
            [data-testid="stSidebar"][data-collapsed="false"] {
                min-width: 332px !important;
            }
        }
        [data-testid="stSidebarContent"] {
            padding: 0 1.1rem 1.5rem 1.25rem !important;
            scrollbar-gutter: auto !important;
            overflow-x: hidden !important;
            box-sizing: border-box !important;
        }
        [data-testid="stSidebarUserContent"] {
            padding: 0.75rem 0.25rem 1.25rem 0.25rem !important;
            margin-left: 0 !important;
            transform: none !important;
            width: 100% !important;
            box-sizing: border-box !important;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label {
            margin-left: 0 !important;
            transform: none !important;
            max-width: 100%;
            overflow-wrap: break-word;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] > div {
            gap: 0.42rem;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            align-items: flex-start !important;
            padding: 0.25rem 0.35rem;
            border-radius: 8px;
            line-height: 1.4;
            transition: background-color 0.15s ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background-color: #EFF6FF;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label p {
            font-size: 0.89rem !important;
            line-height: 1.42 !important;
            white-space: normal !important;
        }
        .sidebar-brand {
            background: linear-gradient(135deg, #0B2545 0%, #134074 100%);
            color: #FFFFFF;
            padding: 0.9rem 1rem;
            border-radius: 10px;
            margin-bottom: 0.9rem;
            box-shadow: 0 2px 8px rgba(11, 37, 69, 0.12);
        }
        .sidebar-brand-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #FFFFFF;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.78rem;
            color: #DBEAFE;
            margin: 0.2rem 0 0 0;
        }
        .sidebar-active-pill {
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 4px solid #134074;
            border-radius: 8px;
            padding: 0.65rem 0.8rem;
            margin-top: 0.5rem;
            font-size: 0.82rem;
            color: #1E3A8A;
            line-height: 1.45;
        }

        /* --- Hero Header --- */
        .main-header {
            background: linear-gradient(135deg, #0B2545 0%, #134074 68%, #1E4E8C 100%);
            color: #FFFFFF;
            padding: 1.55rem 1.85rem;
            border-radius: 14px;
            margin-bottom: 1rem;
            border: 1px solid rgba(191, 219, 254, 0.25);
            box-shadow: 0 6px 20px rgba(11, 37, 69, 0.12);
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.7rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.25;
        }
        .main-header p {
            margin: 0.45rem 0 0 0;
            color: #E2E8F0;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        .header-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.85rem;
        }
        .header-pill {
            display: inline-block;
            background-color: rgba(239, 246, 255, 0.14);
            border: 1px solid rgba(191, 219, 254, 0.35);
            color: #EFF6FF;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            letter-spacing: 0.02em;
        }

        /* --- Educational Disclaimer & Section Headings --- */
        .disclaimer-box {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 5px solid #D97706;
            padding: 0.95rem 1.15rem;
            border-radius: 10px;
            margin-bottom: 1.25rem;
            color: #78350F;
            font-size: 0.91rem;
            line-height: 1.55;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .section-heading {
            margin: 1.35rem 0 0.55rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 2px solid #E2E8F0;
        }
        .section-heading-eyebrow {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #1D4ED8;
            background-color: #EFF6FF;
            border: 1px solid #DBEAFE;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            margin-bottom: 0.35rem;
        }
        .section-heading-title {
            font-size: 1.22rem;
            font-weight: 700;
            color: #0B2545;
            margin: 0;
        }
        .form-group-label {
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #134074;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.3rem;
            margin: 0.25rem 0 0.65rem 0;
        }
        .lab-subpanel {
            background-color: #F8FAFC;
            border: 1px solid #DBEAFE;
            border-left: 4px solid #2563EB;
            border-radius: 10px;
            padding: 0.7rem 0.95rem;
            margin: 0.75rem 0 0.5rem 0;
            font-size: 0.88rem;
            color: #1E3A8A;
        }

        /* --- Forms, Inputs & Primary Buttons --- */
        [data-testid="stForm"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.25rem 1.35rem 1.35rem 1.35rem;
            box-shadow: 0 2px 12px rgba(11, 37, 69, 0.05);
        }
        [data-baseweb="input"] > div,
        [data-baseweb="select"] > div {
            border-radius: 8px !important;
            border-color: #CBD5E1 !important;
            background-color: #FFFFFF !important;
        }
        [data-baseweb="input"] > div:focus-within,
        [data-baseweb="select"] > div:focus-within {
            border-color: #2563EB !important;
            box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.14) !important;
        }
        [data-testid="stFormSubmitButton"] button,
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0B2545 0%, #134074 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid #0B2545 !important;
            border-radius: 8px !important;
            padding: 0.55rem 1.35rem !important;
            min-height: 44px;
            font-weight: 600 !important;
            letter-spacing: 0.01em;
            box-shadow: 0 2px 8px rgba(11, 37, 69, 0.16);
            transition: background 0.15s ease, box-shadow 0.15s ease;
        }
        [data-testid="stFormSubmitButton"] button:hover,
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #134074 0%, #1D4ED8 100%) !important;
            border-color: #134074 !important;
            box-shadow: 0 4px 12px rgba(19, 64, 116, 0.24);
        }

        /* --- KPI Metric Cards --- */
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #134074;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 2px 8px rgba(11, 37, 69, 0.04);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.8rem !important;
            font-weight: 600 !important;
            color: #475569 !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.42rem !important;
            font-weight: 700 !important;
            color: #0B2545 !important;
            font-variant-numeric: tabular-nums;
        }

        /* --- Prediction Result Banners --- */
        .result-banner-pos {
            background-color: #FEF2F2;
            border: 1px solid #FECACA;
            border-left: 6px solid #DC2626;
            padding: 1.1rem 1.3rem;
            border-radius: 12px;
            color: #7F1D1D;
            margin: 0.8rem 0 1rem 0;
            box-shadow: 0 2px 10px rgba(220, 38, 38, 0.06);
        }
        .result-banner-neg {
            background-color: #ECFDF5;
            border: 1px solid #A7F3D0;
            border-left: 6px solid #059669;
            padding: 1.1rem 1.3rem;
            border-radius: 12px;
            color: #064E3B;
            margin: 0.8rem 0 1rem 0;
            box-shadow: 0 2px 10px rgba(5, 150, 105, 0.06);
        }
        .result-banner-inc {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 6px solid #D97706;
            padding: 1.1rem 1.3rem;
            border-radius: 12px;
            color: #78350F;
            margin: 0.8rem 0 1rem 0;
            box-shadow: 0 2px 10px rgba(217, 119, 6, 0.08);
        }
        .status-badge-pos, .status-badge-neg, .status-badge-inc {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .status-badge-pos {
            background-color: #FEE2E2;
            color: #991B1B;
            border: 1px solid #FCA5A5;
        }
        .status-badge-neg {
            background-color: #D1FAE5;
            color: #065F46;
            border: 1px solid #6EE7B7;
        }
        .status-badge-inc {
            background-color: #FEF3C7;
            color: #92400E;
            border: 1px solid #FCD34D;
        }
        .banner-title {
            font-size: 1.18rem;
            font-weight: 700;
            margin: 0.15rem 0 0.3rem 0;
        }
        .banner-meta {
            font-size: 0.92rem;
            font-variant-numeric: tabular-nums;
        }

        /* --- Contextual Neighbor, Guidance, About & Table Cards --- */
        .neighbor-box {
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 5px solid #1D4ED8;
            padding: 1rem 1.2rem;
            border-radius: 12px;
            margin-top: 0.85rem;
            color: #1E293B;
            font-size: 0.93rem;
            line-height: 1.55;
            box-shadow: 0 2px 8px rgba(11, 37, 69, 0.04);
        }
        .guidance-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #134074;
            padding: 1rem 1.2rem;
            border-radius: 12px;
            margin: 0.5rem 0 0.85rem 0;
            color: #1E293B;
            font-size: 0.94rem;
            line-height: 1.6;
            box-shadow: 0 2px 8px rgba(11, 37, 69, 0.04);
        }
        .about-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #134074;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 2px 10px rgba(11, 37, 69, 0.04);
        }
        .about-card h3 {
            margin-top: 0;
            font-size: 1.05rem;
            color: #0B2545;
        }
        [data-testid="stExpander"] {
            border: 1px solid #E2E8F0 !important;
            border-radius: 10px !important;
            background-color: #FFFFFF !important;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            overflow: hidden;
        }

        /* --- Mobile Responsive Adjustments --- */
        @media (max-width: 768px) {
            [data-testid="stMainBlockContainer"].block-container {
                padding: 3.75rem 0.95rem 2rem 0.95rem;
            }
            [data-testid="stSidebarContent"] {
                padding: 0 0.95rem 1.25rem 1.1rem !important;
            }
            .main-header {
                padding: 1.15rem 1.1rem;
                border-radius: 12px;
            }
            .main-header h1 {
                font-size: 1.3rem;
            }
            .main-header p {
                font-size: 0.86rem;
            }
            [data-testid="stForm"] {
                padding: 0.9rem 0.85rem;
            }
            [data-testid="stMetric"] {
                padding: 0.7rem 0.8rem;
                margin-bottom: 0.4rem;
            }
            [data-testid="stMetricValue"] {
                font-size: 1.2rem !important;
            }
            .banner-title {
                font-size: 1.03rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_section_heading(eyebrow: str, title: str) -> None:
    """Render a consistent navy section header with a subtle blue eyebrow tag."""
    st.markdown(
        f"""
        <div class="section-heading">
            <span class="section-heading-eyebrow">{html.escape(eyebrow)}</span>
            <h3 class="section-heading-title">{html.escape(title)}</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render top deep-navy healthcare project banner."""
    st.markdown(
        """
        <div class="main-header">
            <h1>Diabetes Risk Prediction &amp; Graph Analysis Explorer</h1>
            <p>Educational Classification Estimate &bull; Cross-Sectional Survey (BRFSS 2015) &amp; Clinical Profiles</p>
            <div class="header-pills">
                <span class="header-pill">CDC BRFSS 2015 Survey</span>
                <span class="header-pill">Clinical Cohorts B1 &amp; B2</span>
                <span class="header-pill">CatBoost + Similarity Graph Explorer</span>
            </div>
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


_PLAIN_MODEL_LABELS = {
    "control": "Standard model (individual details only)",
    "1hop": "Graph model — 1-Hop (adds nearby profile patterns)",
    "2hop": "Extended graph model — 1&2-Hop (adds wider profile patterns)",
}


def render_prediction_results(
    result: dict,
    user_bmi: float,
    user_htn: int,
    warnings: list[str],
    branch_comparison_rows: list[dict] | None = None,
) -> None:
    """Display redesigned prediction, held-out performance, SHAP, and neighbor panels."""
    cfg = result["dataset_config"]
    has_missing = bool(result.get("has_missing", False))

    for w in warnings:
        if w.startswith("Some optional answers ("):
            if result.get("inconclusive", False):
                st.warning(
                    "Some answers were marked 'Not sure'. To avoid guessing, the app checked several realistic "
                    "possibilities using patterns from the research data. Because these possibilities produced "
                    "different results, the final result may be uncertain."
                )
            else:
                st.warning(
                    "Some answers were marked 'Not sure'. To avoid guessing, the app checked realistic "
                    "possibilities using patterns from the research data before reaching this result."
                )
        else:
            st.warning(w)

    # --- SECTION 1: PLAIN-LANGUAGE PREDICTION RESULT ---
    _render_section_heading("Your Result", "What this profile looks like compared with the study records")

    if has_missing:
        scen = result["scenario_summary"]
        is_exact = scen["sampling_method"] == "exact_cartesian"
        n_eval = scen["n_scenarios_evaluated"]
        n_total = scen["total_possible_combinations"]
        if result["inconclusive"]:
            outcome_title = "We couldn't reach a clear result"
            if is_exact:
                outcome_explanation = (
                    "Because some answers were marked 'Not sure', we tested all "
                    f"{n_eval} realistic combinations from the study data instead of guessing one answer. "
                    "Depending on those missing details, some combinations looked more like records labelled with "
                    "diabetes while others looked more like records not labelled with diabetes. "
                    "Because the answer could go either way, we cannot give a clear single result."
                )
            else:
                outcome_explanation = (
                    "Because several answers were marked 'Not sure', there were too many possible combinations "
                    f"({n_total:,} total) to test every one, so we checked {n_eval} realistic examples from the study data. "
                    "Some examples landed on one side of the model's comparison point and others landed on the opposite side. "
                    "Because the missing details change the outcome, we cannot give a clear single result "
                    "(note: the score range in the research details reflects those 64 checked scenarios, not every possible combination)."
                )
            banner_cls = "result-banner-inc"
            badge_cls = "status-badge-inc"
        else:
            side_plain = (
                "records labelled with diabetes"
                if result["above_cutoff"]
                else "records not labelled with diabetes"
            )
            outcome_title = (
                "This profile is more similar to records labelled with diabetes in the research dataset."
                if result["above_cutoff"]
                else "This profile is more similar to records not labelled with diabetes in the research dataset."
            )
            if is_exact:
                outcome_explanation = (
                    "Because some answers were marked 'Not sure', we tested all "
                    f"{n_eval} realistic combinations from the study data instead of guessing a single value. "
                    f"Every possible combination stayed on the same side of the model's comparison point, consistently "
                    f"aligning with {side_plain}. This compares patterns in study data and is not a medical diagnosis."
                )
            else:
                outcome_explanation = (
                    "Because several answers were marked 'Not sure', there were too many combinations to test every one "
                    f"({n_total:,} total), so we checked {n_eval} realistic scenarios from the study data. "
                    f"Every checked scenario stayed on the same side — aligning with {side_plain}. "
                    f"Because only {n_eval} of {n_total:,} combinations were tested, untested combinations could still differ, "
                    "and this comparison is not a medical diagnosis or personal probability."
                )
            banner_cls = "result-banner-pos" if result["above_cutoff"] else "result-banner-neg"
            badge_cls = "status-badge-pos" if result["above_cutoff"] else "status-badge-neg"
    else:
        outcome_title = (
            "This profile is more similar to records labelled with diabetes in the research dataset."
            if result["above_cutoff"]
            else "This profile is more similar to records not labelled with diabetes in the research dataset."
        )
        outcome_explanation = (
            "The model compared the details you entered with survey or clinical records in the research dataset. "
            "Based on those patterns, this profile scored at or above the model's comparison point, so it resembles "
            "records labelled with diabetes more closely than typical non-diabetes records in the study. "
            "This is a research pattern comparison, not a medical diagnosis or your actual probability of having diabetes."
            if result["above_cutoff"]
            else "The model compared the details you entered with survey or clinical records in the research dataset. "
            "Based on those patterns, this profile scored below the model's comparison point, so it resembles "
            "records not labelled with diabetes more closely. "
            "This is a research pattern comparison, not a medical diagnosis or your actual probability of having diabetes."
        )
        banner_cls = "result-banner-pos" if result["above_cutoff"] else "result-banner-neg"
        badge_cls = "status-badge-pos" if result["above_cutoff"] else "status-badge-neg"

    plain_badge = (
        "Uncertain result"
        if (has_missing and result["inconclusive"])
        else "Research study comparison"
    )
    st.markdown(
        f"""
        <div class="{banner_cls}">
            <span class="{badge_cls}">{html.escape(plain_badge)}</span>
            <div class="banner-title">{html.escape(outcome_title)}</div>
            <div class="banner-meta">{html.escape(outcome_explanation)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    active_plain_model = _PLAIN_MODEL_LABELS.get(result["model_key"], str(result["graph_mode"]))
    st.caption(f"**Prediction generated by:** {active_plain_model}")

    if has_missing:
        scen = result["scenario_summary"]
        is_exact = scen["sampling_method"] == "exact_cartesian"
        n_eval = scen["n_scenarios_evaluated"]
        n_total = scen["total_possible_combinations"]
        if result["inconclusive"]:
            uncertainty_plain = (
                f"**Why there isn't a clear result:** Answers marked 'Not sure' leave gaps that matter for this profile. "
                f"We checked {'all ' + str(n_eval) + ' possible combinations' if is_exact else f'{n_eval} out of {n_total:,} realistic combinations'}, "
                "and some fell above while others fell below the comparison line. See **Advanced research details** below for scores."
            )
        elif is_exact:
            uncertainty_plain = (
                f"**Why 'Not sure' answers were tested:** Instead of filling missing answers with one average guess, "
                f"we checked all {n_eval} possible combinations. Every one pointed the same way. "
                "See **Advanced research details** below for the exact scores."
            )
        else:
            uncertainty_plain = (
                f"**Why 'Not sure' answers add uncertainty:** With many missing answers, there are {n_total:,} possible combinations. "
                f"We checked {n_eval} realistic possibilities; all {n_eval} pointed the same way, though untested combinations were not exhaustively checked. "
                "See **Advanced research details** below for the sampled score range."
            )
        st.caption(uncertainty_plain)

    st.info(
        "**Please remember:** This is a machine-learning comparison with labels in the study dataset. "
        "It is not a diagnosis, does not tell you whether you have diabetes or your true medical probability, and should not be used "
        "to make treatment decisions. A healthcare professional can assess your health using appropriate tests."
    )

    if result["near_threshold"] and not result.get("inconclusive", False):
        st.warning(
            "**Close to the dividing line:** This result sits very close to the model's comparison point. "
            "Small changes in the answers you entered (such as BMI, age, or blood pressure) could flip which study group "
            "the profile looks closer to, so treat this result as borderline rather than clear-cut."
        )

    with st.sidebar.expander("How was this result calculated?", expanded=False):
        st.markdown("**Your model's calculation**")
        if has_missing:
            st.metric("Weighted scenario score", f"{result['weighted_score']:.4f}")
            st.metric("Scenario score range", f"{result['min_score']:.4f} – {result['max_score']:.4f}")
            st.metric(
                "Evaluated scenarios",
                f"{result['scenario_summary']['n_scenarios_evaluated']} / {result['scenario_summary']['total_possible_combinations']:,}",
            )
        else:
            st.metric("Model score (not a personal diagnosis)", f"{result['model_score']:.4f}")
        st.metric("Frozen decision cutoff / comparison point", f"{result['frozen_threshold']:.4f}")
        st.caption(
            "The model compares its score with a fixed value chosen during research validation. "
            "Meeting or passing that value puts a profile in the diabetes-labelled study group; a lower score "
            "puts it in the non-diabetes study group. The score is not your probability of having diabetes."
        )
        st.markdown("**Model details**")
        st.write(f"Dataset: Cohort {cfg}")
        st.write(f"Model: {result['graph_mode']}")
        st.write(f"Model name: {result['model_name']}")
        st.write(f"Distance from comparison point: {result['distance_to_threshold']:+.4f}")

    with st.expander("Advanced research details: model comparison and technical inputs"):
        st.write(f"**Model configuration:** {result['graph_mode']}")
        st.write(f"**Model name:** {result['model_name']}")
        st.write(f"**Dataset mode:** Cohort {cfg}")
        if has_missing:
            scen = result["scenario_summary"]
            is_exact = scen["sampling_method"] == "exact_cartesian"
            n_eval = scen["n_scenarios_evaluated"]
            n_total = scen["total_possible_combinations"]
            st.write(f"**Answers marked 'Not sure' ({len(result['missing_fields'])}):** {', '.join(result['missing_fields'])}")
            u1, u2, u3, u4 = st.columns(4)
            u1.metric("Weighted Score", f"{result['weighted_score']:.4f}")
            u2.metric("Minimum Score", f"{result['min_score']:.4f}")
            u3.metric("Maximum Score", f"{result['max_score']:.4f}")
            u4.metric("Evaluated Scenarios", f"{n_eval} / {n_total:,}")

            st.write(f"**Weighted scenario score:** {result['weighted_score']:.4f}")
            st.write(f"**Minimum / maximum scenario scores:** {result['min_score']:.4f} – {result['max_score']:.4f}")
            st.write(f"**Number of evaluated scenarios:** {n_eval} / {n_total:,}")
            if is_exact:
                sampling_desc = (
                    f"Exact Cartesian evaluation across all {n_eval} possible combinations. "
                    + (
                        "Classification is robust across all possible combinations."
                        if not result["inconclusive"]
                        else "Scores cross the frozen cutoff across combinations (inconclusive)."
                    )
                )
            else:
                consistency_desc = (
                    f"Consistent across the {n_eval} sampled scenarios (not exhaustive across all possible combinations)."
                    if not result["inconclusive"]
                    else "Sampled scenarios cross the frozen cutoff (inconclusive)."
                )
                sampling_desc = (
                    f"Deterministic sampling (seed={scen['seed']}) of {n_eval} scenarios out of {n_total:,} total possible combinations. "
                    f"Minimum and maximum scores reflect the sampled scenarios, not every mathematically possible combination. {consistency_desc}"
                )
            st.write(f"**Sampling method:** {sampling_desc}")
            st.write(
                f"**Empirical weights & independence assumptions:** Weights use Cohort A development-data distributions from "
                f"**{scen['stratum_description']}**. {scen['independence_note']}"
            )
        else:
            st.write(f"**Model score:** {result['model_score']:.4f}")
        st.write(f"**Frozen decision cutoff / comparison point:** {result['frozen_threshold']:.4f}")
        if branch_comparison_rows:
            st.caption(
                "All three model pathways process the same validated profile independently. "
                "This comparison is included for research transparency."
            )
            st.dataframe(pd.DataFrame(branch_comparison_rows), width="stretch", hide_index=True)
        if result["graph_features_used"] is not None:
            st.markdown("**Graph-derived inputs used by the selected model**")
            gf_df = pd.DataFrame(
                [{"Graph Input Feature": k, "Computed Value": round(v, 6)} for k, v in result["graph_features_used"].items()]
            )
            st.dataframe(gf_df, width="stretch", hide_index=True)

    # --- SECTION 2: STANDARD CONTROL MODEL BENCHMARKS – HELD-OUT TEST DATA ---
    _render_section_heading(
        "Standard Control Benchmarks",
        "2. STANDARD CONTROL MODEL PERFORMANCE – HELD-OUT TEST DATA",
    )
    ctrl_hm = result.get("control_heldout_metrics") or result["heldout_metrics"]
    ctrl_name = result.get("control_model_name", "CatBoost (Control)")
    if result["model_key"] == "control":
        st.caption(
            f"**Standard Control Model Research Benchmarks:** Your profile's score (shown in the research details "
            f"expanders above) is the output for **one profile**. The metrics below summarize the **Standard Control** "
            f"model (`{ctrl_name}`) evaluated once across the held-out Cohort `{cfg}` test set "
            f"(`N = {ctrl_hm['test_N']:,}`, prevalence `{ctrl_hm['test_pos_pct']:.2f}%`)."
        )
    else:
        st.caption(
            f"**Standard Control Model Research Benchmarks (Reference Baseline):** Your current prediction above was "
            f"generated by **{active_plain_model}**. The five metrics below are the **Standard Control** model "
            f"(`{ctrl_name}`) benchmarks evaluated on the held-out Cohort `{cfg}` test set "
            f"(`N = {ctrl_hm['test_N']:,}`, prevalence `{ctrl_hm['test_pos_pct']:.2f}%`) — they do **not** belong "
            f"to the selected Graph model. See **Advanced research details** above to compare held-out Test AP across "
            "all three models."
        )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Standard Control AP", f"{ctrl_hm['test_ap']:.4f}")
    m2.metric("Standard Control Brier", f"{ctrl_hm['brier_score']:.4f}")
    m3.metric("Standard Control 10-Bin ECE", f"{ctrl_hm['ece_10bin']:.4f}")
    m4.metric("Standard Control Recall @ Cutoff", f"{ctrl_hm['recall']:.4f}")
    m5.metric("Standard Control Precision @ Cutoff", f"{ctrl_hm['precision']:.4f}")

    st.info(f"**Calibration Definition:** {ECE_DEFINITION}")

    # --- SECTION 3: SHAP EXPLANATION (TASK 6) ---
    _render_section_heading("What Influenced the Result?", "3. Details That Moved the Model Score")
    if has_missing:
        n_scen = result["scenario_summary"]["n_scenarios_evaluated"]
        st.caption(
            f"Scenario-weighted mean influences calculated across `{n_scen}` evaluated plausible answers from the "
            f"selected **{active_plain_model}** (`{result['graph_mode']}`). Fields marked `Not sure (scenario-weighted)` "
            "reflect averages over empirical scenarios rather than a single entered answer; bars to the right raised "
            "the average log-odds and bars to the left lowered it."
        )
    else:
        st.caption(
            f"These are the five strongest influences calculated by the selected **{active_plain_model}** "
            f"(`{result['graph_mode']}`). Bars to the right pushed the model score higher; bars to the left pushed it lower. "
            "These are statistical model influences, not proof that a factor caused diabetes."
        )

    factors_df = pd.DataFrame(result["top_factors"])
    pos_df = factors_df[factors_df["shap_log_odds"] > 0].sort_values("shap_log_odds", ascending=True)
    neg_df = factors_df[factors_df["shap_log_odds"] <= 0].sort_values("shap_log_odds", ascending=True)
    ordered_df = pd.concat([neg_df, pos_df], axis=0)

    # A redesigned diverging SHAP panel. Only presentation changes here:
    # the original signed SHAP values and model calculations remain untouched.
    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")

    wrapped_labels = [
        textwrap.fill(f"{r['display_name']}  ·  {r['input_value']}", width=34)
        for _, r in ordered_df.iterrows()
    ]
    vals = ordered_df["shap_log_odds"].to_numpy()
    bar_colors = ["#E8795A" if v > 0 else "#4776B8" for v in vals]
    y_positions = np.arange(len(ordered_df))

    bars = ax.barh(
        y_positions,
        vals,
        color=bar_colors,
        height=0.56,
        edgecolor="none",
        zorder=3,
    )
    ax.axvline(0, color="#334155", linewidth=1.35, zorder=2)
    ax.xaxis.grid(True, color="#DCE4EE", linewidth=0.8, linestyle="-", zorder=0)
    ax.set_axisbelow(True)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(wrapped_labels, fontsize=9.5, color="#26364A")
    ax.tick_params(axis="y", length=0, pad=12)
    ax.tick_params(axis="x", labelsize=8.5, colors="#64748B", length=0, pad=8)

    for spine in ax.spines.values():
        spine.set_visible(False)

    max_abs = max(float(np.max(np.abs(vals))) if len(vals) else 0.0, 0.0001)
    x_pad = max_abs * 0.42
    ax.set_xlim(-max_abs - x_pad, max_abs + x_pad)
    ax.set_xlabel("Signed influence on the model score (SHAP log-odds)", fontsize=9, color="#64748B", labelpad=12)

    for bar, value in zip(bars, vals):
        y = bar.get_y() + bar.get_height() / 2
        if value >= 0:
            ax.text(
                value + max_abs * 0.045, y, f"+{value:.4f}",
                va="center", ha="left", fontsize=9, fontweight="bold", color="#A94E37",
            )
        else:
            ax.text(
                value - max_abs * 0.045, y, f"{value:.4f}",
                va="center", ha="right", fontsize=9, fontweight="bold", color="#315F99",
            )

    from matplotlib.patches import Patch
    legend_items = [
        Patch(facecolor="#E8795A", label="Raised the model score"),
        Patch(facecolor="#4776B8", label="Lowered the model score"),
    ]
    ax.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor="#475569",
        handlelength=1.2,
        columnspacing=2.0,
    )
    ax.set_title(
        "What pushed the score up or down?",
        loc="left",
        fontsize=14,
        fontweight="bold",
        color="#102A43",
        pad=27,
    )
    shap_subtitle = (
        f"Top 5 mean influences across {result['scenario_summary']['n_scenarios_evaluated']} scenarios"
        if has_missing
        else "Top 5 influences"
    )
    ax.text(
        0.0, 1.055,
        f"{shap_subtitle}  ·  {result['graph_mode']}  ·  Cohort {cfg}",
        transform=ax.transAxes,
        fontsize=9,
        color="#64748B",
        va="bottom",
    )
    ax.invert_yaxis()
    fig.subplots_adjust(left=0.34, right=0.96, top=0.78, bottom=0.17)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    col_pos, col_neg = st.columns(2)
    with col_pos:
        st.markdown("**Details that moved the score higher**")
        if len(pos_df) == 0:
            st.caption("None among the top 5 factors.")
        else:
            for _, r in pos_df.iloc[::-1].iterrows():
                st.write(f"- **{r['display_name']}** (`{r['input_value']}`): `{r['shap_log_odds']:+.4f}`")
    with col_neg:
        st.markdown("**Details that moved the score lower**")
        if len(neg_df) == 0:
            st.caption("None among the top 5 factors.")
        else:
            for _, r in neg_df.iterrows():
                st.write(f"- **{r['display_name']}** (`{r['input_value']}`): `{r['shap_log_odds']:+.4f}`")

    with st.expander("Technical Details: Exact Signed Log-Odds SHAP Values (All Features)"):
        if has_missing:
            shap_cols = ["display_name", "feature", "input_value", "shap_log_odds", "shap_min", "shap_max", "direction"]
            all_shap_df = pd.DataFrame(result["all_shap_factors"])[shap_cols].rename(
                columns={
                    "display_name": "Feature",
                    "feature": "Column",
                    "input_value": "Profile Input",
                    "shap_log_odds": "Mean SHAP (Log-Odds)",
                    "shap_min": "Min SHAP",
                    "shap_max": "Max SHAP",
                    "direction": "Effect",
                }
            )
            all_shap_df["Profile Input"] = all_shap_df["Profile Input"].astype(str)
        else:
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
    _render_section_heading(
        "Cohort Context",
        "4. Compare with Similar Research Profiles (15 Reference Records)",
    )
    nb = result["neighbor_summary"]
    dist_str = f"{nb['neighbor_mean_dist']:.6f}"

    s1, s2, s3 = st.columns(3)
    s1.metric("Similar reference profiles", f"{nb['n_similar_profiles']}")
    s2.metric("Average BMI in similar profiles", f"{nb['neighbor_avg_bmi']:.2f} kg/m²")
    s3.metric("Reporting high blood pressure", f"{nb['neighbor_htn_pct']:.1f}%")

    compare_tbl = pd.DataFrame(
        [
            {
                "Characteristic": "Body Mass Index (BMI, kg/m²)",
                "Your Profile": f"{user_bmi:.2f}",
                "Average in Similar Profiles": f"{nb['neighbor_avg_bmi']:.2f}",
            },
            {
                "Characteristic": "High Blood Pressure History",
                "Your Profile": "Yes" if user_htn == 1 else "No",
                "Average in Similar Profiles": f"{nb['neighbor_htn_pct']:.1f}% reporting Yes",
            },
        ]
    )
    st.dataframe(compare_tbl, width="stretch", hide_index=True)

    model_effect_note = (
        "<strong>Model Isolation Note:</strong> Because <strong>Control CatBoost</strong> is selected, "
        "this 15-neighbor contextual panel is descriptive only and does <strong>not</strong> affect the Control model's prediction."
        if result["model_key"] == "control"
        else f"<strong>Graph Model Distinction:</strong> Your selected <strong>{html.escape(str(result['graph_mode']))}</strong> model "
        f"uses <code>k = {result['k']}</code> graph-derived input features (shown in Section 1), whereas this contextual "
        f"panel always summarizes the 15-neighbor demonstration for interpretability."
    )

    zero_dist_note = (
        f" A displayed distance of <code>{dist_str}</code> indicates an <strong>exact match</strong> on all matching features "
        "with those 15 development profiles."
        if nb["exact_match_zero_dist"]
        else " A displayed distance of <code>0.000000</code> indicates an exact match on the matching features."
    )

    with st.expander("How are similar profiles selected?"):
        st.write(f"Each entered profile is compared with reference records using {nb['distance_metric']}.")
        st.write("The system summarizes the 15 closest records using BMI and high-blood-pressure history. It does not reveal individual records.")
        st.write("A smaller average distance means the selected reference records are closer to the entered profile across the matching fields.")
        st.caption(f"Matching fields: {', '.join(nb['matching_fields'])}. Average scaled distance: {dist_str}.")

    missing_ctx_note = (
        f"<br/><strong>Scenario Uncertainty Context:</strong> Optional fields marked 'Not sure' "
        f"(<code>{html.escape(', '.join(result['missing_fields']))}</code>) are not shown as user-entered values "
        "and were aggregated across empirical scenarios; neighbor matching uses only the 5 observed graph fields."
        if has_missing
        else ""
    )

    st.markdown(
        f"""
        <div class="neighbor-box">
            These are aggregate summaries from the 15 closest reference profiles in the research dataset.
            They are shown for context only and do not change your model result or indicate a diagnosis.<br/>
            {model_effect_note}{zero_dist_note}{missing_ctx_note} Individual development records are never exposed.
            The technical matching method and fields are available in the details below.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_educational_guidance(result: dict) -> None:
    """Render plain-language educational guidance with optional research detail."""
    _render_section_heading("Helpful Information", "What should you take away from this result?")

    st.markdown(
        """
        <div class="guidance-card">
            <strong>This is a research result, not a health check.</strong><br/>
            The app compares the information entered with patterns found in its research dataset.
            It cannot tell you whether you have diabetes, predict whether you will develop it,
            or replace a medical assessment.
            <br/><br/>
            <strong>What can you do next?</strong><br/>
            If you are concerned about diabetes or your health, speak with a qualified healthcare
            professional. They can decide whether tests such as HbA1c or blood glucose are appropriate
            and explain what the results mean for you.
            <br/><br/>
            Do not start, stop, or change medication or treatment based on this app.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "**Learn more from trusted health organisations:**\n"
        "- [NIDDK: Diabetes Tests & Diagnosis](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis)\n"
        "- [CDC: Diabetes Basics](https://www.cdc.gov/diabetes/about/)"
    )

    ctrl_hm = result.get("control_heldout_metrics") or result["heldout_metrics"]
    with st.expander("Research note: how reliable are the model scores?"):
        st.write(
            "The research team also checked how closely model scores aligned with the recorded "
            "dataset labels across groups of test records. This is called calibration. It describes "
            "model behaviour across a dataset; it does not measure your personal chance of having diabetes."
        )
        st.caption(
            f"Standard Control model 10-bin Expected Calibration Error (ECE): {ctrl_hm['ece_10bin']:.4f}. "
            "This is a held-out research benchmark for the Standard Control model, not an individual health measurement."
        )

    st.caption(
        "This educational tool does not provide medication instructions, treatment plans, "
        "or individualized medical advice."
    )


def _render_research_csv(csv_path: Path, eyebrow: str, title: str, description: str) -> None:
    """Safely read and render a Phase 6 evaluation CSV table without exposing tracebacks."""
    _render_section_heading(eyebrow, title)
    if not csv_path.is_file():
        st.warning(
            f"{description} is currently unavailable because `{csv_path.name}` is missing from `outputs/tables/`."
        )
        return
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        st.warning(
            f"{description} could not be displayed because `{csv_path.name}` is unreadable or corrupted."
        )
        return
    if df.empty or len(df.columns) == 0:
        st.warning(
            f"{description} could not be displayed because `{csv_path.name}` contains no valid rows."
        )
        return
    st.dataframe(df, width="stretch")


def _render_research_figure(fig_path: Path, caption: str, description: str) -> None:
    """Safely validate and render a Phase 6 diagnostic figure without exposing tracebacks."""
    if not fig_path.is_file():
        st.warning(
            f"{description} is currently unavailable because `{fig_path.name}` is missing from `outputs/figures/`."
        )
        return
    try:
        raw_bytes = fig_path.read_bytes()
        if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Invalid PNG header")
        try:
            import io
            from PIL import Image

            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.verify()
        except ImportError:
            pass
        st.image(raw_bytes, caption=caption, width="stretch")
    except Exception:
        st.warning(
            f"{description} could not be displayed because `{fig_path.name}` is unreadable or corrupted."
        )


def render_research_findings(project_root: Path) -> None:
    """Display verified Phase 4-6 results honestly, including null graph gain & B2 bias."""
    _render_section_heading("Empirical Evidence", "Research Findings & Statistical Evaluation (Phases 4–6)")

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

    _render_research_csv(
        table_dir / "phase6_final_comparison.csv",
        "Evaluation Tables",
        "Master Held-Out Test Comparison (A, B1, B2)",
        "The master held-out test comparison table",
    )
    _render_research_csv(
        table_dir / "phase6_bootstrap_results.csv",
        "Significance Testing",
        "1,000-Group Paired Bootstrap 95% Confidence Intervals",
        "The 1,000-group paired bootstrap results table",
    )

    _render_section_heading("Diagnostic Figures", "Bootstrap & Calibration Visualizations")
    col_left, col_right = st.columns(2)
    with col_left:
        _render_research_figure(
            fig_dir / "phase6_bootstrap_comparison.png",
            caption="1,000-Group Paired Bootstrap 95% CIs for ΔAP",
            description="The bootstrap comparison figure",
        )
    with col_right:
        _render_research_figure(
            fig_dir / "phase6_calibration_curves.png",
            caption="10-Quantile-Bin Probability Calibration on Held-Out Test",
            description="The calibration curves figure",
        )


def render_about_page() -> None:
    """Display project abstract, cohort details, methodology, and limitations cleanly."""
    _render_section_heading("Study Overview", "About This Project")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="about-card">
                <h3>Research Question</h3>
                <p><em>When two people have similar health profiles, can summaries of their surrounding neighborhood in a
                similarity graph help a classifier (CatBoost) classify recorded diabetes status more accurately?</em></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="about-card">
                <h3>Two Independent Cross-Sectional Cohorts</h3>
                <ul>
                    <li><strong>Cohort A — CDC BRFSS 2015 Survey (<code>249,049</code> eligible rows):</strong>
                        Excluded <code>4,631</code> prediabetes (<code>1</code>) rows, kept <code>0</code>
                        (<code>213,703</code>) and remapped <code>2</code> to binary <code>Class 1</code> (<code>35,346</code>).</li>
                    <li><strong>Cohort B — Clinical Dataset (<code>100,000</code> rows):</strong> Evaluated on identical
                        held-out respondents in <strong>B1</strong> (6 non-lab features) and <strong>B2</strong>
                        (all 8 features including <code>HbA1c_level</code> and <code>blood_glucose_level</code>).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="about-card">
                <h3>Deployed Model Configurations (<code>A</code>, <code>B1</code>, <code>B2</code>)</h3>
                <p>All three model families from the research study are exported and validated:</p>
                <ol>
                    <li><strong>Control CatBoost:</strong> Individual profile features only (primary top-AP benchmark).</li>
                    <li><strong>One-Hop Graph CatBoost:</strong> Individual features plus 1-hop development-neighbor summaries.</li>
                    <li><strong>One-Hop + Two-Hop Graph CatBoost:</strong> Individual features plus 1-hop and 2-hop union summaries.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="about-card">
                <h3>Methodological Safeguards</h3>
                <ul>
                    <li><strong>Duplicate-Aware Splitting:</strong> Hashed predictor profiles grouped via 5-fold
                        <code>StratifiedGroupKFold</code> (<code>seed=42</code>).</li>
                    <li><strong>Zero Leakage:</strong> Per-fold preprocessing and training-only non-lab similarity graphs.</li>
                    <li><strong>Threshold Policy:</strong> Target precision <code>0.35</code> frozen on pooled
                        out-of-fold development predictions (<code>0.1831</code> for A Control).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
