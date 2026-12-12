"""Aligned inference, per-model TreeSHAP, and dev-only graph lookup for Phase 8."""

import importlib
import importlib.util
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_project_root_str = str(PROJECT_ROOT)
if sys.path[:1] != [_project_root_str]:
    if _project_root_str in sys.path:
        sys.path.remove(_project_root_str)
    sys.path.insert(0, _project_root_str)
importlib.invalidate_caches()

_expected_src_dir = (PROJECT_ROOT / "src").resolve()
_cached_src = sys.modules.get("src")
if _cached_src is not None:
    _src_paths = [Path(p).resolve() for p in getattr(_cached_src, "__path__", [])]
    _src_file = getattr(_cached_src, "__file__", None)
    if _expected_src_dir not in _src_paths and (
        _src_file is None or Path(_src_file).resolve().parent != _expected_src_dir
    ):
        for _mod in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
            sys.modules.pop(_mod, None)

from src.graph_construction import GRAPH_A_FEATURES, GRAPH_B_FEATURES
try:
    from src.graph_features import (
        ONE_HOP_COLS,
        TWO_HOP_COLS,
        compute_one_hop_summaries,
        compute_two_hop_summaries,
    )
except ModuleNotFoundError:
    _gf_path = _expected_src_dir / "graph_features.py"
    if not _gf_path.is_file():
        raise
    _spec = importlib.util.spec_from_file_location("src.graph_features", _gf_path)
    if _spec is None or _spec.loader is None:
        raise
    _gf_mod = importlib.util.module_from_spec(_spec)
    sys.modules["src.graph_features"] = _gf_mod
    if "src" in sys.modules:
        setattr(sys.modules["src"], "graph_features", _gf_mod)
    _spec.loader.exec_module(_gf_mod)
    ONE_HOP_COLS = _gf_mod.ONE_HOP_COLS
    TWO_HOP_COLS = _gf_mod.TWO_HOP_COLS
    compute_one_hop_summaries = _gf_mod.compute_one_hop_summaries
    compute_two_hop_summaries = _gf_mod.compute_two_hop_summaries
from src.preprocessing import (
    COHORT_A_FEATURES,
    COHORT_B1_FEATURES,
    COHORT_B1_NUMERIC,
    COHORT_B2_FEATURES,
    COHORT_B2_NUMERIC,
    COHORT_B_BINARY,
    COHORT_B_NOMINAL,
)


MODEL_MODE_OPTIONS = {
    "control": "Control CatBoost (Individual Features Only)",
    "1hop": "One-Hop Graph CatBoost (Individual + 1-Hop Summaries)",
    "2hop": "One-Hop + Two-Hop Graph CatBoost (Individual + 1&2-Hop Summaries)",
}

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
    "graph_1hop_mean_bmi": "1-Hop Neighbor Avg BMI",
    "graph_1hop_htn_share": "1-Hop Neighbor Hypertension Share",
    "graph_1hop_mean_dist": "1-Hop Mean Scaled Distance",
    "graph_2hop_mean_bmi": "2-Hop Union Avg BMI",
    "graph_2hop_htn_share": "2-Hop Union Hypertension Share",
    "graph_2hop_mean_dist": "2-Hop Union Mean Scaled Distance",
}


class ArtifactBundle:
    """Container holding all 9 frozen CatBoost models, imputers, metadata, and dev graph indices."""

    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = artifacts_dir
        with open(artifacts_dir / "metadata.json", "r", encoding="utf-8") as fh:
            self.metadata = json.load(fh)

        self.models: dict[tuple[str, str], CatBoostClassifier] = {}
        self.imputers: dict[str, object] = {}

        for cfg in ("A", "B1", "B2"):
            self.imputers[cfg] = joblib.load(artifacts_dir / f"imputer_{cfg}.joblib")
            for mode_key, meta in self.metadata["models"][cfg].items():
                cb = CatBoostClassifier()
                cb.load_model(str(artifacts_dir / meta["model_file"]))
                assert list(cb.feature_names_) == meta["feature_names"], (
                    f"Feature order mismatch for {cfg}/{mode_key}"
                )
                self.models[(cfg, mode_key)] = cb

        self.graphs = {}
        for g_fam in ("A", "B"):
            self.graphs[g_fam] = {
                "prep": joblib.load(artifacts_dir / f"graph_prep_{g_fam}.joblib"),
                "nn": joblib.load(artifacts_dir / f"graph_nn_{g_fam}.joblib"),
                "ref_bmi": np.load(artifacts_dir / f"graph_ref_bmi_{g_fam}.npy"),
                "ref_htn": np.load(artifacts_dir / f"graph_ref_htn_{g_fam}.npy"),
                "X_ref": np.load(artifacts_dir / f"graph_X_ref_{g_fam}.npy"),
            }

        self.ref_nbrs = {}
        for g_fam, k_req in [("A", 30), ("B", 5), ("B", 30)]:
            npz = np.load(artifacts_dir / f"graph_ref_nbrs_{g_fam}_k{k_req}.npz")
            self.ref_nbrs[(g_fam, k_req)] = npz["ref_nbrs"]


def load_artifacts(project_root: Path = PROJECT_ROOT) -> ArtifactBundle:
    """Load pre-exported frozen models, imputers, metadata, and dev graph indices."""
    return ArtifactBundle(project_root / "models" / "dashboard")


def build_model_input_row(
    cleaned_row: dict,
    config_name: str,
    imputer,
) -> tuple[pd.DataFrame, list[str]]:
    """Format a validated input dict identically to the Phase 4 base CatBoost pipeline."""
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


def compute_single_row_graph_features(
    cleaned_row: dict,
    config_name: str,
    k_val: int,
    include_2hop: bool,
    bundle: ArtifactBundle,
) -> pd.DataFrame:
    """Compute 1-hop (and optional 2-hop) graph features identically to Phase 5."""
    g_fam = "A" if config_name == "A" else "B"
    g_cols = GRAPH_A_FEATURES if g_fam == "A" else GRAPH_B_FEATURES
    g = bundle.graphs[g_fam]

    q_df = pd.DataFrame([{col: cleaned_row[col] for col in g_cols}])
    X_q = g["prep"].transform(q_df).astype(np.float32)

    dists, idx = g["nn"].kneighbors(X_q, n_neighbors=int(k_val))
    dists = dists.astype(np.float32)
    idx = idx.astype(np.int32)

    df_1h = compute_one_hop_summaries(idx, dists, g["ref_bmi"], g["ref_htn"])
    if not include_2hop:
        return df_1h[ONE_HOP_COLS]

    ref_nbrs = bundle.ref_nbrs[(g_fam, int(k_val))]
    df_2h = compute_two_hop_summaries(
        X_query=X_q,
        X_ref=g["X_ref"],
        q_nbr_indices=idx,
        ref_nbr_indices=ref_nbrs,
        ref_bmi=g["ref_bmi"],
        ref_htn=g["ref_htn"],
        exclude_self=False,
    )
    return pd.concat([df_1h[ONE_HOP_COLS], df_2h[TWO_HOP_COLS]], axis=1)


def query_aggregated_neighbors(
    cleaned_row: dict,
    config_name: str,
    bundle: ArtifactBundle,
) -> dict:
    """Return strictly aggregated statistics across the 15-neighbor contextual lookup."""
    g_fam = "A" if config_name == "A" else "B"
    g_cols = GRAPH_A_FEATURES if g_fam == "A" else GRAPH_B_FEATURES
    g = bundle.graphs[g_fam]
    k_ctx = int(bundle.metadata.get("context_graph_k", 15))

    q_df = pd.DataFrame([{col: cleaned_row[col] for col in g_cols}])
    X_q = g["prep"].transform(q_df).astype(np.float32)
    dists, idx = g["nn"].kneighbors(X_q, n_neighbors=k_ctx)

    nbr_idx = idx[0]
    avg_bmi = float(g["ref_bmi"][nbr_idx].mean())
    htn_pct = float(g["ref_htn"][nbr_idx].mean() * 100.0)
    mean_dist = float(dists[0].mean())

    matching_fields = (
        ["BMI", "Age", "PhysActivity", "HighBP", "HighChol"]
        if g_fam == "A"
        else ["age", "bmi", "hypertension", "heart_disease", "smoking_history (one-hot)"]
    )

    return {
        "n_similar_profiles": int(len(nbr_idx)),
        "neighbor_avg_bmi": avg_bmi,
        "neighbor_htn_pct": htn_pct,
        "neighbor_mean_dist": mean_dist,
        "exact_match_zero_dist": bool(mean_dist < 1e-9),
        "matching_fields": matching_fields,
        "distance_metric": "Scaled Euclidean distance (continuous/ordinal scaled with StandardScaler; weight=1.0 per feature)",
    }


def predict_profile(
    cleaned_row: dict,
    config_name: str,
    bundle: ArtifactBundle,
    model_mode: str = "control",
) -> dict:
    """Run aligned prediction, exact model-specific TreeSHAP, and contextual neighbor lookup."""
    if config_name not in ("A", "B1", "B2"):
        raise ValueError(f"Unsupported config_name: {config_name!r}")
    if model_mode not in ("control", "1hop", "2hop"):
        raise ValueError(f"Unsupported model_mode: {model_mode!r}")

    meta = bundle.metadata["models"][config_name][model_mode]
    cb_model = bundle.models[(config_name, model_mode)]
    imputer = bundle.imputers[config_name]

    X_base, cat_cols = build_model_input_row(cleaned_row, config_name, imputer)
    graph_features_used = None

    if model_mode == "control":
        X_row = X_base
    else:
        include_2hop = model_mode == "2hop"
        g_feats = compute_single_row_graph_features(
            cleaned_row=cleaned_row,
            config_name=config_name,
            k_val=int(meta["k"]),
            include_2hop=include_2hop,
            bundle=bundle,
        )
        graph_features_used = {col: float(g_feats[col].iloc[0]) for col in g_feats.columns}
        X_row = pd.concat([X_base.reset_index(drop=True), g_feats.reset_index(drop=True)], axis=1)

    assert list(X_row.columns) == meta["feature_names"], (
        f"Feature mismatch for {config_name}/{model_mode}: {list(X_row.columns)} vs {meta['feature_names']}"
    )

    pool = Pool(X_row, cat_features=cat_cols)
    score = float(cb_model.predict_proba(X_row)[0, 1])
    threshold = float(meta["frozen_threshold"])
    above_cutoff = bool(score >= threshold)
    predicted_class = int(above_cutoff)

    # Exact TreeSHAP values computed strictly on the active selected model.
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
                "direction": "Pushed higher (+)" if sval > 0 else "Pushed lower (-)",
            }
        )
    factor_rows.sort(key=lambda item: abs(item["shap_log_odds"]), reverse=True)

    neighbor_summary = query_aggregated_neighbors(cleaned_row, config_name, bundle)

    return {
        "dataset_config": config_name,
        "model_key": model_mode,
        "graph_mode": meta["graph_mode"],
        "model_name": meta["model_name"],
        "k": int(meta["k"]),
        "n_features": int(meta["n_features"]),
        "predicted_class": predicted_class,
        "above_cutoff": above_cutoff,
        "model_score": score,
        "frozen_threshold": threshold,
        "distance_to_threshold": score - threshold,
        "near_threshold": abs(score - threshold) <= 0.05,
        "heldout_metrics": {
            "test_N": int(meta["test_N"]),
            "test_pos_pct": float(meta["test_pos_pct"]),
            "test_ap": float(meta["test_ap"]),
            "brier_score": float(meta["brier_score"]),
            "ece_10bin": float(meta["ece_10bin"]),
            "recall": float(meta["recall"]),
            "precision": float(meta["precision"]),
            "specificity": float(meta["specificity"]),
            "ap_gain_vs_control": float(meta["ap_gain_vs_control"]),
            "ci_95_lower": meta["ci_95_lower"],
            "ci_95_upper": meta["ci_95_upper"],
            "crosses_zero": meta["crosses_zero"],
            "total_runtime_sec": float(meta["total_runtime_sec"]),
        },
        "top_factors": factor_rows[:5],
        "all_shap_factors": factor_rows,
        "graph_features_used": graph_features_used,
        "neighbor_summary": neighbor_summary,
    }


def predict_all_branches(
    cleaned_row: dict,
    config_name: str,
    bundle: ArtifactBundle,
) -> list[dict]:
    """Evaluate Control, 1-Hop, and 1&2-Hop branches on the same profile for comparison."""
    rows = []
    for mode_key in ("control", "1hop", "2hop"):
        res = predict_profile(cleaned_row, config_name, bundle, model_mode=mode_key)
        rows.append(
            {
                "model_key": mode_key,
                "Model": res["graph_mode"],
                "Graph k": str(res["k"]) if res["k"] > 0 else "—",
                "Features": res["n_features"],
                "Model Score": round(res["model_score"], 4),
                "Frozen Cutoff": round(res["frozen_threshold"], 4),
                "Pattern": "ABOVE CUTOFF" if res["above_cutoff"] else "BELOW CUTOFF",
                "Held-Out Test AP": round(res["heldout_metrics"]["test_ap"], 4),
            }
        )
    return rows
