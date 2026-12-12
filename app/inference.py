"""Inference, SHAP factor explanation, and dev-neighborhood summary lookup for Phase 7."""

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph_construction import GRAPH_A_FEATURES, GRAPH_B_FEATURES
from src.preprocessing import (
    COHORT_A_FEATURES,
    COHORT_B1_FEATURES,
    COHORT_B1_NUMERIC,
    COHORT_B2_FEATURES,
    COHORT_B2_NUMERIC,
    COHORT_B_BINARY,
    COHORT_B_NOMINAL,
)


FEATURE_DISPLAY_NAMES = {
    "HighBP": "High Blood Pressure History",
    "HighChol": "High Cholesterol History",
    "CholCheck": "Cholesterol Check (Past 5 yrs)",
    "BMI": "Body Mass Index (BMI)",
    "bmi": "Body Mass Index (BMI)",
    "Smoker": "Lifetime Smoking (100+ cigarettes)",
    "Stroke": "Stroke History",
    "HeartDiseaseorAttack": "Heart Disease / Heart Attack",
    "PhysActivity": "Physical Activity (Past 30 days)",
    "Fruits": "Daily Fruit Intake",
    "Veggies": "Daily Vegetable Intake",
    "HvyAlcoholConsump": "Heavy Alcohol Consumption",
    "AnyHealthcare": "Healthcare Coverage",
    "NoDocbcCost": "Skipped Doctor Due to Cost",
    "GenHlth": "Self-Rated General Health (1–5)",
    "MentHlth": "Unwell Mental Health Days (0–30)",
    "PhysHlth": "Unwell Physical Health Days (0–30)",
    "DiffWalk": "Difficulty Walking / Climbing Stairs",
    "Sex": "Reported Sex (0=Female, 1=Male)",
    "Age": "BRFSS Age Band (1–13)",
    "age": "Age (years)",
    "Education": "Education Scale (1–6)",
    "Income": "Income Scale (1–8)",
    "gender": "Gender",
    "hypertension": "Hypertension History",
    "heart_disease": "Heart Disease History",
    "smoking_history": "Smoking History",
    "HbA1c_level": "HbA1c Level (%)",
    "blood_glucose_level": "Blood Glucose Level (mg/dL)",
}


class ArtifactBundle:
    """Container holding frozen CatBoost models, imputers, metadata, and dev-only graph indices."""

    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = artifacts_dir
        with open(artifacts_dir / "metadata.json", "r", encoding="utf-8") as fh:
            self.metadata = json.load(fh)

        self.models = {}
        self.imputers = {}
        for cfg in ("A", "B1", "B2"):
            cb = CatBoostClassifier()
            cb.load_model(str(artifacts_dir / f"catboost_{cfg}.cbm"))
            self.models[cfg] = cb
            self.imputers[cfg] = joblib.load(artifacts_dir / f"imputer_{cfg}.joblib")

        self.graphs = {}
        for g_fam in ("A", "B"):
            self.graphs[g_fam] = {
                "prep": joblib.load(artifacts_dir / f"graph_prep_{g_fam}.joblib"),
                "nn": joblib.load(artifacts_dir / f"graph_nn_{g_fam}.joblib"),
                "ref_bmi": np.load(artifacts_dir / f"graph_ref_bmi_{g_fam}.npy"),
                "ref_htn": np.load(artifacts_dir / f"graph_ref_htn_{g_fam}.npy"),
            }


def load_artifacts(project_root: Path = PROJECT_ROOT) -> ArtifactBundle:
    """Load pre-exported frozen models, imputers, metadata, and dev graph indices."""
    return ArtifactBundle(project_root / "models" / "dashboard")


def build_model_input_row(
    cleaned_row: dict,
    config_name: str,
    imputer,
) -> tuple[pd.DataFrame, list[str]]:
    """Format a validated input dict identically to the Phase 4 CatBoost pipeline."""
    raw_df = pd.DataFrame([cleaned_row])

    if config_name == "A":
        cols = COHORT_A_FEATURES
        X_row = pd.DataFrame(imputer.transform(raw_df[cols]), columns=cols)
        return X_row, []

    num_cols = (COHORT_B1_NUMERIC if config_name == "B1" else COHORT_B2_NUMERIC) + COHORT_B_BINARY
    all_cols = COHORT_B1_FEATURES if config_name == "B1" else COHORT_B2_FEATURES

    X_num = pd.DataFrame(imputer.transform(raw_df[num_cols]), columns=num_cols)
    X_row = pd.DataFrame(index=raw_df.index)
    for col in all_cols:
        if col in COHORT_B_NOMINAL:
            X_row[col] = raw_df[col].fillna("Unknown").astype(str)
        else:
            X_row[col] = X_num[col]

    return X_row, list(COHORT_B_NOMINAL)


def query_aggregated_neighbors(
    cleaned_row: dict,
    config_name: str,
    bundle: ArtifactBundle,
) -> dict:
    """Return strictly aggregated statistics across k=15 similar development profiles."""
    g_fam = "A" if config_name == "A" else "B"
    g_cols = GRAPH_A_FEATURES if g_fam == "A" else GRAPH_B_FEATURES
    g = bundle.graphs[g_fam]

    q_df = pd.DataFrame([{col: cleaned_row[col] for col in g_cols}])
    X_q = g["prep"].transform(q_df).astype(np.float32)
    dists, idx = g["nn"].kneighbors(X_q, n_neighbors=int(bundle.metadata["graph_k"]))

    nbr_idx = idx[0]
    avg_bmi = float(g["ref_bmi"][nbr_idx].mean())
    htn_pct = float(g["ref_htn"][nbr_idx].mean() * 100.0)
    mean_dist = float(dists[0].mean())

    return {
        "n_similar_profiles": int(len(nbr_idx)),
        "neighbor_avg_bmi": round(avg_bmi, 2),
        "neighbor_htn_pct": round(htn_pct, 1),
        "neighbor_mean_dist": round(mean_dist, 3),
    }


def predict_profile(
    cleaned_row: dict,
    config_name: str,
    bundle: ArtifactBundle,
) -> dict:
    """Run frozen CatBoost prediction, per-row SHAP explanation, and aggregated neighbor lookup."""
    if config_name not in ("A", "B1", "B2"):
        raise ValueError(f"Unsupported config_name: {config_name!r}")

    meta = bundle.metadata["models"][config_name]
    cb_model = bundle.models[config_name]
    imputer = bundle.imputers[config_name]

    X_row, cat_cols = build_model_input_row(cleaned_row, config_name, imputer)
    pool = Pool(X_row, cat_features=cat_cols)

    score = float(cb_model.predict_proba(X_row)[0, 1])
    threshold = float(meta["frozen_threshold"])
    predicted_class = int(score >= threshold)

    # Exact TreeSHAP contributions for this single profile (last column is base value).
    shap_vals = cb_model.get_feature_importance(pool, type="ShapValues")[0, :-1]
    feature_names = list(X_row.columns)

    factor_rows = []
    for fname, sval in zip(feature_names, shap_vals):
        val = X_row[fname].iloc[0]
        factor_rows.append(
            {
                "feature": fname,
                "display_name": FEATURE_DISPLAY_NAMES.get(fname, fname),
                "input_value": val,
                "shap_log_odds": float(sval),
                "direction": "Higher score association" if sval > 0 else "Lower score association",
            }
        )
    factor_rows.sort(key=lambda item: abs(item["shap_log_odds"]), reverse=True)

    neighbor_summary = query_aggregated_neighbors(cleaned_row, config_name, bundle)

    return {
        "dataset_config": config_name,
        "model_name": meta["model_name"],
        "predicted_class": predicted_class,
        "model_score": score,
        "frozen_threshold": threshold,
        "distance_to_threshold": score - threshold,
        "near_threshold": abs(score - threshold) <= 0.05,
        "test_ap": float(meta["test_ap"]),
        "brier_score": float(meta["brier_score"]),
        "ece_10bin": float(meta["ece_10bin"]),
        "top_factors": factor_rows[:5],
        "neighbor_summary": neighbor_summary,
    }
