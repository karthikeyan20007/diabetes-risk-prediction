"""Streamlit Explanation & Guidance Dashboard (Phase 8 Aligned Architecture)."""

from pathlib import Path
import importlib
import sys
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _path in (str(APP_DIR), str(PROJECT_ROOT)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
importlib.invalidate_caches()

from components import (
    inject_custom_css,
    render_about_page,
    render_educational_guidance,
    render_header,
    render_medical_disclaimer,
    render_prediction_results,
    render_research_findings,
)
from inference import (
    ArtifactLoadError,
    MODEL_MODE_OPTIONS,
    load_artifacts,
    predict_all_branches,
    predict_profile,
)
from validation import (
    BRFSS_AGE_OPTIONS,
    EDUCATION_OPTIONS,
    GENHLTH_OPTIONS,
    INCOME_OPTIONS,
    calculate_bmi_from_cm_kg,
    validate_clinical_input,
    validate_survey_input,
)


st.set_page_config(
    page_title="Diabetes Risk Prediction & Graph Analysis Explorer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="auto",
)

SIDEBAR_MODEL_LABELS = {
    "control": "Control CatBoost (Individual Features\u00A0Only)",
    "1hop": "One-Hop Graph CatBoost (Individual +\u00A01-Hop Summaries)",
    "2hop": "One-Hop + Two-Hop Graph CatBoost (Individual +\u00A01&2-Hop Summaries)",
}


@st.cache_resource
def get_bundle():
    """Load pre-exported frozen models, imputers, metadata, and dev graph indices once."""
    return load_artifacts(PROJECT_ROOT)


SURVEY_PRESETS = {
    "Test B — High-Score Profile (Fictional Survey)": {
        "Age": 10, "BMI": 33.0, "HighBP": 1, "HighChol": 1, "CholCheck": 1,
        "Smoker": 1, "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 0,
        "Fruits": 0, "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1,
        "NoDocbcCost": 0, "GenHlth": 4, "MentHlth": 5.0, "PhysHlth": 10.0,
        "DiffWalk": 1, "Sex": 1, "Education": 4, "Income": 5,
    },
    "Test C — Near-Cutoff Profile (Fictional Survey)": {
        "Age": 9, "BMI": 28.0, "HighBP": 1, "HighChol": 0, "CholCheck": 1,
        "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 1,
        "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1,
        "NoDocbcCost": 0, "GenHlth": 3, "MentHlth": 0.0, "PhysHlth": 2.0,
        "DiffWalk": 0, "Sex": 0, "Education": 5, "Income": 6,
    },
    "Test A — Low-Score Profile (Fictional Survey)": {
        "Age": 4, "BMI": 23.0, "HighBP": 0, "HighChol": 0, "CholCheck": 1,
        "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 1,
        "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1,
        "NoDocbcCost": 0, "GenHlth": 2, "MentHlth": 0.0, "PhysHlth": 0.0,
        "DiffWalk": 0, "Sex": 0, "Education": 6, "Income": 8,
    },
}

CLINICAL_PRESETS = {
    "Fictional Typical Adult (Custom/Valid)": {
        "gender": "Female", "age": 52.0, "hypertension": 1, "heart_disease": 0,
        "smoking_history": "never", "bmi": 31.2, "HbA1c_level": 6.2, "blood_glucose_level": 145.0,
    },
    "Fictional Near-Cutoff Profile": {
        "gender": "Male", "age": 56.0, "hypertension": 1, "heart_disease": 0,
        "smoking_history": "former", "bmi": 29.5, "HbA1c_level": 5.7, "blood_glucose_level": 126.0,
    },
    "Fictional Lower-Score Profile": {
        "gender": "Female", "age": 29.0, "hypertension": 0, "heart_disease": 0,
        "smoking_history": "never", "bmi": 22.4, "HbA1c_level": 4.8, "blood_glucose_level": 90.0,
    },
}


def render_survey_mode(bundle, model_mode: str) -> None:
    """Mode A: CDC BRFSS 2015 survey inputs and prediction."""
    st.markdown(
        """
        <div class="section-heading">
            <span class="section-heading-eyebrow">Survey Mode &bull; Cohort A</span>
            <h2 class="section-heading-title">Mode A: Lifestyle Survey (CDC BRFSS 2015)</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(
        "Answer the questions below using the choices that best match the survey information. "
        "The fields are pre-filled with a fictional example, so review and replace them before submitting. "
        "This research demo compares a profile with patterns in the survey dataset; it does not diagnose diabetes."
    )

    preset_name = st.selectbox(
        "Optional: fill the form with a fictional example",
        list(SURVEY_PRESETS.keys()),
        help="These are made-up examples for demonstrating the app. Selecting one fills the fields; you can edit every answer."
    )
    st.caption("Tip: Check every field before submitting. The sample values are not your personal health information.")
    preset = SURVEY_PRESETS[preset_name]

    if "survey_bmi_input" not in st.session_state or st.session_state.get("survey_last_preset") != preset_name:
        st.session_state["survey_bmi_input"] = float(preset["BMI"])
        st.session_state["survey_last_preset"] = preset_name
        st.session_state.pop("survey_last_submission", None)

    with st.expander("Need help finding your BMI? Calculate it from height (cm) and weight (kg)", expanded=False):
        st.caption(
            "Enter height in centimetres and weight in kilograms to calculate BMI = weight (kg) / [height (m)]². "
            "You can apply the result to the form below or enter BMI manually inside the form."
        )
        hc1, hc2, hc3 = st.columns([1, 1, 1])
        with hc1:
            calc_height_cm = st.number_input(
                "Height (cm)",
                min_value=0.0,
                max_value=300.0,
                value=170.0,
                step=1.0,
                format="%.1f",
                key="survey_calc_height_cm",
                help="Enter adult height in centimetres (accepted range: 100.0–250.0 cm).",
            )
        with hc2:
            calc_weight_kg = st.number_input(
                "Weight (kg)",
                min_value=0.0,
                max_value=400.0,
                value=70.0,
                step=0.5,
                format="%.1f",
                key="survey_calc_weight_kg",
                help="Enter weight in kilograms (accepted range: 25.0–300.0 kg).",
            )

        bmi_ok, calc_bmi, calc_err, calc_warn = calculate_bmi_from_cm_kg(calc_height_cm, calc_weight_kg)
        with hc3:
            if bmi_ok and calc_bmi is not None:
                st.metric("Calculated BMI", f"{calc_bmi:.1f} kg/m²")
                st.caption(f"Formula: {calc_weight_kg:.1f} / ({calc_height_cm / 100.0:.2f})²")
            else:
                st.metric("Calculated BMI", "Invalid input")

        if calc_err:
            st.error(calc_err)
        elif calc_warn:
            st.warning(calc_warn)

        if st.button(
            "Use calculated BMI in form",
            disabled=not bmi_ok,
            key="apply_calculated_bmi_btn",
            help="Copies the calculated BMI above into the Body Mass Index (BMI) field of the survey form.",
        ):
            if bmi_ok and calc_bmi is not None:
                st.session_state["survey_bmi_input"] = float(calc_bmi)
                st.success(
                    f"Applied calculated BMI ({calc_bmi:.1f} kg/m²) from {calc_height_cm:.1f} cm and "
                    f"{calc_weight_kg:.1f} kg to the Survey Form below."
                )

    with st.form("survey_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="form-group-label">Demographics &amp; Cardiometabolic History</div>', unsafe_allow_html=True)
            age_band = st.selectbox(
                "What is your age group?",
                options=[None] + list(BRFSS_AGE_OPTIONS.keys()),
                index=list(BRFSS_AGE_OPTIONS.keys()).index(preset["Age"]) + 1,
                format_func=lambda v: "— Select Age Band —" if v is None else BRFSS_AGE_OPTIONS[v],
                help="Select the age range that contains your current age.",
            )
            bmi = st.number_input(
                "Body Mass Index (BMI)",
                min_value=0.0,
                max_value=200.0,
                step=0.1,
                format="%.1f",
                key="survey_bmi_input",
                help="Enter BMI directly in kg/m², or calculate it from height (cm) and weight (kg) using the BMI calculator above.",
            )
            sex = st.radio(
                "What is your sex?",
                options=[0, 1],
                index=preset["Sex"],
                format_func=lambda x: "Female (0)" if x == 0 else "Male (1)",
                horizontal=True,
                help="Select the option that matches the respondent's sex as recorded in the BRFSS survey.",
            )
            high_bp = st.selectbox(
                "Have you ever been told you have high blood pressure?",
                [0, 1],
                index=preset["HighBP"],
                format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
                help="Answer based on whether a doctor, nurse, or other healthcare professional has told you that you have high blood pressure.",
            )
            high_chol = st.selectbox(
                "Have you ever been told you have high cholesterol?",
                [0, 1],
                index=preset["HighChol"],
                format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
                help="Answer based on whether a doctor, nurse, or other healthcare professional has told you that your blood cholesterol is high.",
            )
            chol_check = st.selectbox(
                "Have you had your cholesterol checked within the past 5 years?",
                [0, 1, "Not sure"],
                index=preset["CholCheck"],
                format_func=lambda x: "Not sure" if x == "Not sure" else ("No (0)" if x == 0 else "Yes (1)"),
                help="Select Yes if a doctor, nurse, or clinic checked your blood cholesterol within the last 5 years, or Not sure if you cannot recall.",
            )
            phys_act = st.selectbox(
                "Have you done any physical activity in the past 30 days?",
                [0, 1],
                index=preset["PhysActivity"],
                format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
                help="Include physical activity or exercise outside of your regular job, such as walking, cycling, sports, and exercise.",
            )

        with c2:
            st.markdown('<div class="form-group-label">Health Status &amp; Clinical Conditions</div>', unsafe_allow_html=True)
            gen_hlth = st.selectbox(
                "How would you rate your general health?",
                list(GENHLTH_OPTIONS.keys()),
                index=preset["GenHlth"] - 1,
                format_func=lambda v: GENHLTH_OPTIONS[v],
                help="Choose the description that best matches the survey response."
            )
            ment_hlth = st.number_input(
                "During the past 30 days, how many days was your mental health not good?",
                min_value=0.0,
                max_value=30.0,
                value=float(preset["MentHlth"]),
                step=1.0,
                help="Enter a number from 0 to 30 days (including stress, depression, and problems with emotions).",
            )
            ment_hlth_unsure = st.checkbox("Not sure (mental health days)", value=False)
            phys_hlth = st.number_input(
                "During the past 30 days, how many days was your physical health not good?",
                min_value=0.0,
                max_value=30.0,
                value=float(preset["PhysHlth"]),
                step=1.0,
                help="Enter a number from 0 to 30 days (including physical illness and injury).",
            )
            phys_hlth_unsure = st.checkbox("Not sure (physical health days)", value=False)
            diff_walk = st.selectbox(
                "Do you have difficulty walking or climbing stairs?",
                [0, 1],
                index=preset["DiffWalk"],
                format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
                help="In the BRFSS survey, this asks whether you have serious difficulty walking or climbing stairs.",
            )
            stroke = st.selectbox(
                "Have you ever been told you had a stroke?",
                [0, 1],
                index=preset["Stroke"],
                format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
                help="Answer based on whether a doctor, nurse, or other healthcare professional has told you that you had a stroke.",
            )
            heart = st.selectbox(
                "Have you ever been told you have coronary heart disease or had a heart attack?",
                [0, 1],
                index=preset["HeartDiseaseorAttack"],
                format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
                help="Matches the BRFSS question for coronary heart disease (CHD) or myocardial infarction (heart attack).",
            )
            smoker = st.selectbox(
                "Have you smoked at least 100 cigarettes in your entire life?",
                [0, 1, "Not sure"],
                index=preset["Smoker"],
                format_func=lambda x: "Not sure" if x == "Not sure" else ("No (0)" if x == 0 else "Yes (1)"),
                help="100 cigarettes is about 5 packs over your whole lifetime, matching the BRFSS ever-smoker cutoff.",
            )

        with c3:
            st.markdown('<div class="form-group-label">Diet, Care Access &amp; Socioeconomic</div>', unsafe_allow_html=True)
            fruits = st.selectbox(
                "Do you eat fruit at least once per day?",
                [0, 1, "Not sure"],
                index=preset["Fruits"],
                format_func=lambda x: "Not sure" if x == "Not sure" else ("No (0)" if x == 0 else "Yes (1)"),
                help="Select Yes if you usually consume fruit 1 or more times per day.",
            )
            veggies = st.selectbox(
                "Do you eat vegetables at least once per day?",
                [0, 1, "Not sure"],
                index=preset["Veggies"],
                format_func=lambda x: "Not sure" if x == "Not sure" else ("No (0)" if x == 0 else "Yes (1)"),
                help="Select Yes if you usually consume vegetables 1 or more times per day.",
            )
            hvy_alc = st.selectbox(
                "Do you have heavy alcohol consumption?",
                [0, 1, "Not sure"],
                index=preset["HvyAlcoholConsump"],
                format_func=lambda x: "Not sure" if x == "Not sure" else ("No (0)" if x == 0 else "Yes (1)"),
                help="Based on drinking behaviour during the past 30 days, CDC BRFSS 2015 defines 'Yes' as adult men having more than 14 drinks per week or adult women having more than 7 drinks per week (1 drink ≈ 12 oz beer, 5 oz wine, or 1.5 oz spirits).",
            )
            any_hc = st.selectbox(
                "Do you have any kind of healthcare coverage?",
                [0, 1, "Not sure"],
                index=preset["AnyHealthcare"],
                format_func=lambda x: "Not sure" if x == "Not sure" else ("No (0)" if x == 0 else "Yes (1)"),
                help="Includes health insurance, prepaid plans such as HMOs, or government plans such as Medicare or Medicaid.",
            )
            no_doc = st.selectbox(
                "In the past 12 months, could you not see a doctor because of cost?",
                [0, 1, "Not sure"],
                index=preset["NoDocbcCost"],
                format_func=lambda x: "Not sure" if x == "Not sure" else ("No (0)" if x == 0 else "Yes (1)"),
                help="Select Yes if there was a time in the past 12 months when you needed to see a doctor but could not due to cost.",
            )
            edu = st.selectbox(
                "What is the highest level of education you completed?",
                list(EDUCATION_OPTIONS.keys()) + ["Not sure"],
                index=preset["Education"] - 1,
                format_func=lambda v: "Not sure" if v == "Not sure" else EDUCATION_OPTIONS[v],
                help="Choose the closest category matching your highest completed schooling or degree.",
            )
            inc = st.selectbox(
                "Which annual household income range best describes your household?",
                list(INCOME_OPTIONS.keys()) + ["Not sure"],
                index=preset["Income"] - 1,
                format_func=lambda v: "Not sure" if v == "Not sure" else INCOME_OPTIONS[v],
                help="Total combined annual household income before taxes, matching the BRFSS 2015 income brackets.",
            )

        submitted = st.form_submit_button("Show my profile's research result", type="primary")

    if submitted:
        raw_input = {
            "HighBP": high_bp, "HighChol": high_chol, "CholCheck": chol_check,
            "BMI": bmi, "Smoker": smoker, "Stroke": stroke,
            "HeartDiseaseorAttack": heart, "PhysActivity": phys_act,
            "Fruits": fruits, "Veggies": veggies, "HvyAlcoholConsump": hvy_alc,
            "AnyHealthcare": any_hc, "NoDocbcCost": no_doc, "GenHlth": gen_hlth,
            "MentHlth": None if ment_hlth_unsure else ment_hlth,
            "PhysHlth": None if phys_hlth_unsure else phys_hlth,
            "DiffWalk": diff_walk,
            "Sex": sex, "Age": age_band, "Education": edu, "Income": inc,
        }
        ok, errors, warnings, cleaned = validate_survey_input(raw_input)
        if not ok:
            st.session_state.pop("survey_last_submission", None)
            for err in errors:
                st.error(err)
        else:
            st.session_state["survey_last_submission"] = {
                "cleaned": cleaned,
                "warnings": warnings,
                "branches": predict_all_branches(cleaned, "A", bundle),
            }

    active_survey = st.session_state.get("survey_last_submission")
    if active_survey is not None:
        cleaned = active_survey["cleaned"]
        result = predict_profile(cleaned, "A", bundle, model_mode=model_mode)
        render_prediction_results(
            result,
            cleaned["BMI"],
            int(cleaned["HighBP"]),
            active_survey["warnings"],
            branch_comparison_rows=active_survey["branches"],
        )
        render_educational_guidance(result)


def render_clinical_mode(bundle, model_mode: str) -> None:
    """Mode B: Clinical Dataset B1 (6 non-lab features) and B2 (8 features + units)."""
    st.markdown(
        """
        <div class="section-heading">
            <span class="section-heading-eyebrow">Clinical Mode &bull; Cohorts B1 &amp; B2</span>
            <h2 class="section-heading-title">Mode B: Clinical Profile (B1 Non-Lab &amp; B2 With Labs)</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sub_mode = st.radio(
        "Choose Clinical Feature Set",
        options=["B1", "B2"],
        format_func=lambda m: (
            "B1 — Non-Laboratory Profile (6 features)"
            if m == "B1"
            else "B2 — Laboratory-Assisted Profile (all 8 features incl. HbA1c & Glucose)"
        ),
        horizontal=True,
    )

    if sub_mode == "B2":
        st.warning(
            "**B2 Label-Construction Note:** Cohort B2 uses `HbA1c_level` (`%`) and `blood_glucose_level` "
            "(`mg/dL`). As shown in Phase 4 & 6 audits, high B2 scores reflect diagnostic cutoff rules in "
            "the dataset's recorded label rather than future risk prediction."
        )

    preset_name = st.selectbox(
        "Optional: fill the form with a fictional example",
        list(CLINICAL_PRESETS.keys()),
        help="These examples are fictional and only demonstrate the app. Selecting one fills the fields; you can edit every answer."
    )
    st.caption("Review all pre-filled values before submitting. Use the B1/B2 selector to choose which research feature set to demonstrate.")
    preset = CLINICAL_PRESETS[preset_name]
    if (
        st.session_state.get("clinical_last_sub_mode") != sub_mode
        or st.session_state.get("clinical_last_preset") != preset_name
    ):
        st.session_state["clinical_last_sub_mode"] = sub_mode
        st.session_state["clinical_last_preset"] = preset_name
        st.session_state.pop("clinical_last_submission", None)

    with st.form("clinical_form"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="form-group-label">About the Person</div>', unsafe_allow_html=True)
            age = st.number_input("Age (years)", min_value=0.0, max_value=120.0, value=float(preset["age"]), step=1.0)
            bmi = st.number_input("BMI (kg/m²)", min_value=0.0, max_value=200.0, value=float(preset["bmi"]), step=0.5)
            gender = st.selectbox("Gender", options=["Female", "Male", "Other"], index=["Female", "Male", "Other"].index(preset["gender"]))

        with c2:
            st.markdown('<div class="form-group-label">Health and Smoking History</div>', unsafe_allow_html=True)
            hypertension = st.selectbox("Hypertension History", [0, 1], index=preset["hypertension"], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            heart_disease = st.selectbox("Heart Disease History", [0, 1], index=preset["heart_disease"], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            smoke_options = ["never", "former", "current", "not current", "ever", "No Info", "Other / Unlisted"]
            smoking_choice = st.selectbox(
                "Smoking History",
                options=smoke_options,
                index=smoke_options.index(preset["smoking_history"]),
            )
            custom_smoke = st.text_input(
                "Custom Smoking Text (only if 'Other / Unlisted' selected)",
                value="unlisted_category",
            )

        if sub_mode == "B2":
            st.markdown(
                """
                <div class="lab-subpanel">
                    <strong>Lab test values (B2 only):</strong>
                    Enter HbA1c as a percentage (%) and blood glucose in mg/dL.
                    Use the units shown on the lab report. Do not convert units in this form.
                </div>
                """,
                unsafe_allow_html=True,
            )
            l1, l2, l3, l4 = st.columns(4)
            with l1:
                hba1c = st.number_input("HbA1c Level", min_value=0.0, max_value=30.0, value=float(preset["HbA1c_level"]), step=0.1)
            with l2:
                hba1c_unit = st.selectbox("HbA1c Unit", options=["%", "mmol/mol (unsupported)", "Missing"])
            with l3:
                glucose = st.number_input("Blood Glucose Level", min_value=0.0, max_value=1000.0, value=float(preset["blood_glucose_level"]), step=1.0)
            with l4:
                glucose_unit = st.selectbox("Blood Glucose Unit", options=["mg/dL", "mmol/L (unsupported)", "Missing"])
        else:
            hba1c, hba1c_unit, glucose, glucose_unit = None, None, None, None

        submitted = st.form_submit_button("Show my profile's research result", type="primary")

    if submitted:
        smoke_val = custom_smoke if smoking_choice == "Other / Unlisted" else smoking_choice
        raw_input = {
            "gender": gender,
            "age": age,
            "hypertension": hypertension,
            "heart_disease": heart_disease,
            "smoking_history": smoke_val,
            "bmi": bmi,
        }
        if sub_mode == "B2":
            raw_input.update(
                {
                    "HbA1c_level": hba1c,
                    "hba1c_unit": hba1c_unit,
                    "blood_glucose_level": glucose,
                    "glucose_unit": glucose_unit,
                }
            )

        ok, errors, warnings, cleaned = validate_clinical_input(raw_input, mode=sub_mode)
        if not ok:
            st.session_state.pop("clinical_last_submission", None)
            for err in errors:
                st.error(err)
        else:
            st.session_state["clinical_last_submission"] = {
                "sub_mode": sub_mode,
                "cleaned": cleaned,
                "warnings": warnings,
                "branches": predict_all_branches(cleaned, sub_mode, bundle),
            }

    active_clin = st.session_state.get("clinical_last_submission")
    if active_clin is not None and active_clin.get("sub_mode") == sub_mode:
        cleaned = active_clin["cleaned"]
        result = predict_profile(cleaned, sub_mode, bundle, model_mode=model_mode)
        render_prediction_results(
            result,
            cleaned["bmi"],
            int(cleaned["hypertension"]),
            active_clin["warnings"],
            branch_comparison_rows=active_clin["branches"],
        )
        render_educational_guidance(result)


def main() -> None:
    inject_custom_css()
    render_header()
    render_medical_disclaimer()

    try:
        bundle = get_bundle()
    except Exception as exc:
        st.error(
            "Required project model files could not be loaded, so this application cannot generate "
            "predictions right now. Please ask the application administrator to restore or verify the "
            "deployment artifacts."
        )
        diag_msg = (
            str(exc)
            if isinstance(exc, ArtifactLoadError)
            else f"{type(exc).__name__} while loading deployment artifacts"
        )
        with st.expander("Administrator / developer diagnostic details", expanded=False):
            st.caption(f"Diagnostic summary: `{diag_msg}`")
        st.stop()

    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">Diabetes Risk &amp; Graph Explorer</div>
            <div class="sidebar-brand-sub">Phase 1 Healthcare Research UI</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Section",
        [
            "Survey Mode (Cohort A)",
            "Clinical Mode (Cohort B1 & B2)",
            "Research Findings & Evaluation",
            "About the Project",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "The standard model is selected by default. You can explore research alternatives below."
    )
    with st.sidebar.expander("Advanced Research Settings"):
        model_mode = st.radio(
            "Model configuration",
            options=list(MODEL_MODE_OPTIONS.keys()),
            index=0,
            format_func=lambda k: {
                "control": "Standard model — individual details only",
                "1hop": "Graph model — adds nearby profile patterns",
                "2hop": "Extended graph model — adds wider profile patterns",
            }[k],
            key="advanced_model_configuration",
        )
        st.caption(
            "These options compare different research model designs. The graph versions add "
            "similarity-based information from reference profiles. They are optional and do not "
            "represent different medical tests or diagnoses."
        )
        st.caption(
            "The standard Control model had the highest held-out Test AP across the evaluated "
            "A, B1, and B2 cohorts. Graph features did not show a meaningful overall improvement."
        )

    if page == "Survey Mode (Cohort A)":
        render_survey_mode(bundle, model_mode)
    elif page == "Clinical Mode (Cohort B1 & B2)":
        render_clinical_mode(bundle, model_mode)
    elif page == "Research Findings & Evaluation":
        render_research_findings(PROJECT_ROOT)
    else:
        render_about_page()


if __name__ == "__main__":
    main()
