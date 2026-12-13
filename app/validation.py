"""Data-dictionary input validation for Survey (A) and Clinical (B1/B2) modes."""

import math
from typing import Any


BRFSS_AGE_OPTIONS = {
    1: "18–24 (Band 1)",
    2: "25–29 (Band 2)",
    3: "30–34 (Band 3)",
    4: "35–39 (Band 4)",
    5: "40–44 (Band 5)",
    6: "45–49 (Band 6)",
    7: "50–54 (Band 7)",
    8: "55–59 (Band 8)",
    9: "60–64 (Band 9)",
    10: "65–69 (Band 10)",
    11: "70–74 (Band 11)",
    12: "75–79 (Band 12)",
    13: "80+ (Band 13)",
}

GENHLTH_OPTIONS = {
    1: "1 — Excellent",
    2: "2 — Very Good",
    3: "3 — Good",
    4: "4 — Fair",
    5: "5 — Poor",
}

EDUCATION_OPTIONS = {
    1: "1 — Never attended / Kindergarten only",
    2: "2 — Grades 1–8 (Elementary)",
    3: "3 — Grades 9–11 (Some high school)",
    4: "4 — Grade 12 / GED (High school graduate)",
    5: "5 — College 1–3 years",
    6: "6 — College 4+ years (Graduate)",
}

INCOME_OPTIONS = {
    1: "1 — Less than $10,000",
    2: "2 — $10,000 to < $15,000",
    3: "3 — $15,000 to < $20,000",
    4: "4 — $20,000 to < $25,000",
    5: "5 — $25,000 to < $35,000",
    6: "6 — $35,000 to < $50,000",
    7: "7 — $50,000 to < $75,000",
    8: "8 — $75,000 or more",
}

KNOWN_GENDERS = {"Female", "Male", "Other"}
KNOWN_SMOKING = {"never", "former", "current", "not current", "ever", "No Info"}

SURVEY_BINARY_FIELDS = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex",
]


SURVEY_OPTIONAL_FIELDS = {
    "CholCheck",
    "Smoker",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "MentHlth",
    "PhysHlth",
    "Education",
    "Income",
}


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return False


def _is_unsure_or_missing(val: Any) -> bool:
    if _is_missing(val):
        return True
    if isinstance(val, str) and val.strip().lower() in {"not sure", "unsure", "unknown"}:
        return True
    return False


def _to_float(val: Any) -> float | None:
    if _is_missing(val):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def validate_survey_input(raw: dict[str, Any]) -> tuple[bool, list[str], list[str], dict[str, Any]]:
    """Validate Cohort A (BRFSS 2015) inputs against the Phase 3 data dictionary."""
    errors: list[str] = []
    warnings: list[str] = []
    cleaned: dict[str, Any] = {}

    # Age band (1-13)
    age_val = _to_float(raw.get("Age"))
    if age_val is None or age_val < 1 or age_val > 13 or int(age_val) != age_val:
        errors.append("Age band is required and must be an integer between 1 (18–24) and 13 (80+).")
    else:
        cleaned["Age"] = float(int(age_val))

    # BMI (plausible range 10.0 - 100.0; dataset observed 12 - 98)
    bmi_val = _to_float(raw.get("BMI"))
    if bmi_val is None:
        errors.append("BMI is required.")
    elif bmi_val < 10.0 or bmi_val > 100.0:
        errors.append(f"Implausible BMI ({bmi_val:.2f} kg/m^2). Enter a value between 10.0 and 100.0.")
    else:
        if bmi_val < 12.0 or bmi_val > 65.0:
            warnings.append(f"BMI {bmi_val:.1f} is in an extreme range compared with most survey respondents.")
        cleaned["BMI"] = float(bmi_val)

    missing_optional: list[str] = []

    # Ordinal scales (GenHlth required; Education & Income optional)
    for field, lo, hi, label in [
        ("GenHlth", 1, 5, "General Health (1–5)"),
        ("Education", 1, 6, "Education Level (1–6)"),
        ("Income", 1, 8, "Income Scale (1–8)"),
    ]:
        raw_val = raw.get(field)
        if field in SURVEY_OPTIONAL_FIELDS and _is_unsure_or_missing(raw_val):
            cleaned[field] = None
            missing_optional.append(field)
            continue
        val = _to_float(raw_val)
        if val is None or val < lo or val > hi or int(val) != val:
            errors.append(f"{label} must be an integer between {lo} and {hi}.")
        else:
            cleaned[field] = float(int(val))

    # Health days (0-30, optional)
    for field, label in [
        ("MentHlth", "Mental Health Unwell Days"),
        ("PhysHlth", "Physical Health Unwell Days"),
    ]:
        raw_val = raw.get(field)
        if field in SURVEY_OPTIONAL_FIELDS and _is_unsure_or_missing(raw_val):
            cleaned[field] = None
            missing_optional.append(field)
            continue
        val = _to_float(raw_val)
        if val is None or val < 0 or val > 30:
            errors.append(f"{label} must be between 0 and 30 days.")
        else:
            cleaned[field] = float(val)

    # Binary 0/1 flags (subset optional)
    for field in SURVEY_BINARY_FIELDS:
        raw_val = raw.get(field)
        if field in SURVEY_OPTIONAL_FIELDS and _is_unsure_or_missing(raw_val):
            cleaned[field] = None
            missing_optional.append(field)
            continue
        val = _to_float(raw_val)
        if val is None or val not in (0.0, 1.0):
            errors.append(f"Field '{field}' must be 0 (No/Female) or 1 (Yes/Male).")
        else:
            cleaned[field] = float(int(val))

    if missing_optional:
        warnings.append(
            f"Some optional answers ({len(missing_optional)} field(s): {', '.join(missing_optional)}) "
            "were marked 'Not sure'. Instead of substituting single training medians, the dashboard evaluated "
            "plausible answers weighted by Cohort A development-data distributions (conditioned on age group, "
            "sex, and general health) and reports the aggregated weighted score, min–max range, and cutoff uncertainty."
        )

    return len(errors) == 0, errors, warnings, cleaned


def validate_clinical_input(
    raw: dict[str, Any],
    mode: str = "B1",
) -> tuple[bool, list[str], list[str], dict[str, Any]]:
    """Validate Cohort B (B1 non-lab or B2 with labs & units) against data dictionary."""
    if mode not in ("B1", "B2"):
        raise ValueError(f"mode must be 'B1' or 'B2', got {mode!r}")

    errors: list[str] = []
    warnings: list[str] = []
    cleaned: dict[str, Any] = {}

    # Age (0.0 - 120.0 years; raw observed 0.08 - 80.0)
    age_val = _to_float(raw.get("age"))
    if age_val is None:
        errors.append("Age is required (0.0 to 120.0 years).")
    elif age_val < 0.0 or age_val > 120.0:
        errors.append(f"Implausible age ({age_val}). Enter an age between 0.0 and 120.0 years.")
    else:
        if age_val < 18.0:
            warnings.append("Age is under 18 years; adult clinical guidance and BMI bands may not apply directly.")
        cleaned["age"] = float(age_val)

    # BMI (10.0 - 100.0; raw observed 10.01 - 95.69)
    bmi_val = _to_float(raw.get("bmi"))
    if bmi_val is None:
        errors.append("BMI is required.")
    elif bmi_val < 10.0 or bmi_val > 100.0:
        errors.append(f"Implausible BMI ({bmi_val:.2f} kg/m^2). Enter a value between 10.0 and 100.0.")
    else:
        if bmi_val < 15.0 or bmi_val > 60.0:
            warnings.append(f"BMI {bmi_val:.1f} is outside typical bounds (15–60 kg/m^2).")
        cleaned["bmi"] = float(bmi_val)

    # Binary indicators
    for field, label in [("hypertension", "Hypertension"), ("heart_disease", "Heart Disease")]:
        val = _to_float(raw.get(field))
        if val is None or val not in (0.0, 1.0):
            errors.append(f"{label} must be 0 (No) or 1 (Yes).")
        else:
            cleaned[field] = int(val)

    # Gender (explicit unknown preservation)
    raw_gender = raw.get("gender")
    if _is_missing(raw_gender):
        errors.append("Gender is required ('Female', 'Male', 'Other', or 'Unknown').")
    else:
        g_str = str(raw_gender).strip()
        if g_str in KNOWN_GENDERS:
            cleaned["gender"] = g_str
        else:
            cleaned["gender"] = "Unknown"
            warnings.append(
                f"Unrecognized gender '{g_str}' was explicitly mapped to 'Unknown' to match training handling."
            )

    # Smoking history (explicit unknown preservation for unrecognized/missing category)
    raw_smoke = raw.get("smoking_history")
    if _is_missing(raw_smoke):
        cleaned["smoking_history"] = "Unknown"
        warnings.append("Missing smoking history was explicitly mapped to 'Unknown' (as in training).")
    else:
        s_str = str(raw_smoke).strip()
        if s_str in KNOWN_SMOKING:
            cleaned["smoking_history"] = s_str
        else:
            cleaned["smoking_history"] = "Unknown"
            warnings.append(
                f"Unknown smoking category '{s_str}' was preserved explicitly as 'Unknown' to match training."
            )

    # Laboratory values & required units for B2
    if mode == "B2":
        hba1c_unit = str(raw.get("hba1c_unit", "")).strip()
        if hba1c_unit != "%":
            errors.append("Invalid or missing HbA1c unit: '%' is required for Model B2.")

        hba1c_val = _to_float(raw.get("HbA1c_level"))
        if hba1c_val is None:
            errors.append("HbA1c level (%) is required for Mode B2.")
        elif hba1c_val < 2.0 or hba1c_val > 20.0:
            errors.append(f"Implausible HbA1c level ({hba1c_val}%). Expected between 2.0% and 20.0%.")
        else:
            cleaned["HbA1c_level"] = float(hba1c_val)

        gluc_unit = str(raw.get("glucose_unit", "")).strip()
        if gluc_unit != "mg/dL":
            errors.append("Invalid or missing blood glucose unit: 'mg/dL' is required for Model B2.")

        gluc_val = _to_float(raw.get("blood_glucose_level"))
        if gluc_val is None:
            errors.append("Blood glucose level (mg/dL) is required for Mode B2.")
        elif gluc_val < 40.0 or gluc_val > 600.0:
            errors.append(
                f"Implausible blood glucose level ({gluc_val} mg/dL). Expected between 40 and 600 mg/dL."
            )
        else:
            cleaned["blood_glucose_level"] = float(gluc_val)

    return len(errors) == 0, errors, warnings, cleaned


def calculate_bmi_from_cm_kg(
    height_cm: Any,
    weight_kg: Any,
) -> tuple[bool, float | None, str | None, str | None]:
    """Calculate BMI = weight_kg / (height_m ** 2) after validating height (cm) and weight (kg).

    Returns (ok, bmi_rounded, error_message, warning_message).
    """
    errors: list[str] = []

    h_val = _to_float(height_cm)
    if h_val is None:
        errors.append("Height (cm) is required.")
    elif h_val <= 0.0:
        errors.append("Height must be greater than 0 cm.")
    elif h_val < 100.0:
        errors.append(
            f"Unrealistic height ({h_val:.1f} cm). Enter height between 100.0 and 250.0 cm "
            "(use centimetres, e.g. 170 cm rather than 1.70 m)."
        )
    elif h_val > 250.0:
        errors.append(
            f"Unrealistic height ({h_val:.1f} cm). Enter height between 100.0 and 250.0 cm."
        )

    w_val = _to_float(weight_kg)
    if w_val is None:
        errors.append("Weight (kg) is required.")
    elif w_val <= 0.0:
        errors.append("Weight must be greater than 0 kg.")
    elif w_val < 25.0 or w_val > 300.0:
        errors.append(
            f"Unrealistic weight ({w_val:.1f} kg). Enter weight between 25.0 and 300.0 kg."
        )

    if errors:
        return False, None, " ".join(errors), None

    height_m = h_val / 100.0
    bmi_raw = w_val / (height_m ** 2)
    bmi_rounded = round(bmi_raw, 1)

    if bmi_rounded < 10.0 or bmi_rounded > 100.0:
        return (
            False,
            None,
            f"Calculated BMI ({bmi_rounded:.1f} kg/m²) falls outside the plausible Cohort A range (10.0–100.0 kg/m²). Please check height and weight.",
            None,
        )

    warning_msg: str | None = None
    if bmi_rounded < 12.0 or bmi_rounded > 65.0:
        warning_msg = (
            f"Calculated BMI {bmi_rounded:.1f} kg/m² is in an extreme range compared with most survey respondents."
        )

    return True, float(bmi_rounded), None, warning_msg
