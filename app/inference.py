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

try:
    from cohort_a_priors import OPTIONAL_SURVEY_FIELDS, build_scenario_matrix
except ImportError:
    from app.cohort_a_priors import OPTIONAL_SURVEY_FIELDS, build_scenario_matrix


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


class ArtifactLoadError(RuntimeError):
    """Raised when required frozen deployment artifacts are missing or corrupted."""


class ArtifactBundle:
    """Container holding all 9 frozen CatBoost models, imputers, metadata, and dev graph indices."""

    @staticmethod
    def _require_file(path: Path) -> Path:
        if not path.is_file():
            raise ArtifactLoadError(f"Missing required deployment artifact: {path.name}")
        return path

    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = artifacts_dir
        meta_path = self._require_file(artifacts_dir / "metadata.json")
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                self.metadata = json.load(fh)
        except Exception as exc:
            raise ArtifactLoadError(
                f"Failed to parse model metadata '{meta_path.name}': {type(exc).__name__}"
            ) from exc

        self.models: dict[tuple[str, str], CatBoostClassifier] = {}
        self.imputers: dict[str, object] = {}

        for cfg in ("A", "B1", "B2"):
            imp_path = self._require_file(artifacts_dir / f"imputer_{cfg}.joblib")
            try:
                self.imputers[cfg] = joblib.load(imp_path)
            except Exception as exc:
                raise ArtifactLoadError(
                    f"Failed to load required imputer '{imp_path.name}': {type(exc).__name__}"
                ) from exc

            try:
                cfg_models = self.metadata["models"][cfg]
            except Exception as exc:
                raise ArtifactLoadError(
                    f"Metadata entry missing for cohort configuration '{cfg}'"
                ) from exc

            for mode_key, meta in cfg_models.items():
                model_path = self._require_file(artifacts_dir / meta["model_file"])
                try:
                    cb = CatBoostClassifier()
                    cb.load_model(str(model_path))
                except Exception as exc:
                    raise ArtifactLoadError(
                        f"Failed to load required model '{model_path.name}': {type(exc).__name__}"
                    ) from exc
                if list(cb.feature_names_) != meta["feature_names"]:
                    raise ArtifactLoadError(
                        f"Feature schema mismatch for model '{model_path.name}' ({cfg}/{mode_key})"
                    )
                self.models[(cfg, mode_key)] = cb

        self.graphs = {}
        for g_fam in ("A", "B"):
            prep_path = self._require_file(artifacts_dir / f"graph_prep_{g_fam}.joblib")
            nn_path = self._require_file(artifacts_dir / f"graph_nn_{g_fam}.joblib")
            bmi_path = self._require_file(artifacts_dir / f"graph_ref_bmi_{g_fam}.npy")
            htn_path = self._require_file(artifacts_dir / f"graph_ref_htn_{g_fam}.npy")
            xref_path = self._require_file(artifacts_dir / f"graph_X_ref_{g_fam}.npy")
            try:
                self.graphs[g_fam] = {
                    "prep": joblib.load(prep_path),
                    "nn": joblib.load(nn_path),
                    "ref_bmi": np.load(bmi_path),
                    "ref_htn": np.load(htn_path),
                    "X_ref": np.load(xref_path),
                }
            except Exception as exc:
                raise ArtifactLoadError(
                    f"Failed to load similarity graph artifacts for cohort '{g_fam}': {type(exc).__name__}"
                ) from exc

        self.ref_nbrs = {}
        for g_fam, k_req in [("A", 30), ("B", 5), ("B", 30)]:
            npz_path = self._require_file(artifacts_dir / f"graph_ref_nbrs_{g_fam}_k{k_req}.npz")
            try:
                npz = np.load(npz_path)
                self.ref_nbrs[(g_fam, k_req)] = npz["ref_nbrs"]
            except Exception as exc:
                raise ArtifactLoadError(
                    f"Failed to load graph neighbor archive '{npz_path.name}': {type(exc).__name__}"
                ) from exc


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


def _heldout_metrics_dict(meta: dict) -> dict:
    return {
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
    }


def _predict_cohort_a_with_scenarios(
    cleaned_row: dict,
    missing_fields: list[str],
    bundle: ArtifactBundle,
    model_mode: str,
    include_explanations: bool = True,
) -> dict:
    """Evaluate Control, 1-Hop, or 2-Hop across empirical plausible scenarios (<= 64)."""
    meta = bundle.metadata["models"]["A"][model_mode]
    cb_model = bundle.models[("A", model_mode)]
    imputer = bundle.imputers["A"]

    scenario_rows, weights, scenario_meta = build_scenario_matrix(
        cleaned_row=cleaned_row,
        missing_fields=missing_fields,
        max_scenarios=64,
        seed=42,
    )
    raw_df = pd.DataFrame(scenario_rows)
    X_base = pd.DataFrame(imputer.transform(raw_df[COHORT_A_FEATURES]), columns=COHORT_A_FEATURES)

    graph_features_used = None
    if model_mode == "control":
        X_batch = X_base
    else:
        include_2hop = model_mode == "2hop"
        g_feats_row = compute_single_row_graph_features(
            cleaned_row=cleaned_row,
            config_name="A",
            k_val=int(meta["k"]),
            include_2hop=include_2hop,
            bundle=bundle,
        )
        graph_features_used = {col: float(g_feats_row[col].iloc[0]) for col in g_feats_row.columns}
        g_feats_batch = pd.concat([g_feats_row] * len(scenario_rows), ignore_index=True)
        X_batch = pd.concat([X_base.reset_index(drop=True), g_feats_batch.reset_index(drop=True)], axis=1)

    assert list(X_batch.columns) == meta["feature_names"], (
        f"Feature mismatch for A/{model_mode}: {list(X_batch.columns)} vs {meta['feature_names']}"
    )

    probs = cb_model.predict_proba(X_batch)[:, 1].astype(np.float64)
    weighted_score = float(np.sum(weights * probs))
    min_score = float(np.min(probs))
    max_score = float(np.max(probs))
    threshold = float(meta["frozen_threshold"])
    cutoff_share = float(np.sum(weights[probs >= threshold]))

    if min_score < threshold <= max_score:
        inconclusive = True
        is_robust = False
        above_cutoff = None
        predicted_class = None
        classification_status = "INCONCLUSIVE / CUTOFF-SENSITIVE"
    elif min_score >= threshold:
        inconclusive = False
        is_robust = True
        above_cutoff = True
        predicted_class = 1
        classification_status = "ABOVE CUTOFF"
    else:
        inconclusive = False
        is_robust = True
        above_cutoff = False
        predicted_class = 0
        classification_status = "BELOW CUTOFF"

    if include_explanations:
        pool = Pool(X_batch, cat_features=[])
        shap_mat = cb_model.get_feature_importance(pool, type="ShapValues")[:, :-1]
        mean_shap = np.sum(weights[:, None] * shap_mat, axis=0)
        min_shap = np.min(shap_mat, axis=0)
        max_shap = np.max(shap_mat, axis=0)
        feature_names = list(X_batch.columns)

        missing_set = set(missing_fields)
        factor_rows = []
        for fname, sval, smin, smax in zip(feature_names, mean_shap, min_shap, max_shap):
            is_missing = fname in missing_set
            val = "Not sure (scenario-weighted)" if is_missing else X_batch[fname].iloc[0]
            if is_missing and smin < 0.0 < smax:
                direction = "Mixed across scenarios (+/-)"
            else:
                direction = "Pushed higher (+)" if sval > 0 else "Pushed lower (-)"
            factor_rows.append(
                {
                    "feature": fname,
                    "display_name": FEATURE_DISPLAY_NAMES.get(fname, fname),
                    "input_value": val,
                    "shap_log_odds": float(sval),
                    "shap_min": float(smin),
                    "shap_max": float(smax),
                    "is_missing_field": is_missing,
                    "direction": direction,
                }
            )
        factor_rows.sort(key=lambda item: abs(item["shap_log_odds"]), reverse=True)

        neighbor_summary = query_aggregated_neighbors(cleaned_row, "A", bundle)
        neighbor_summary["missing_optional_fields"] = list(missing_fields)
    else:
        factor_rows = []
        neighbor_summary = None

    control_meta = bundle.metadata["models"]["A"]["control"]
    return {
        "dataset_config": "A",
        "model_key": model_mode,
        "graph_mode": meta["graph_mode"],
        "model_name": meta["model_name"],
        "k": int(meta["k"]),
        "n_features": int(meta["n_features"]),
        "has_missing": True,
        "missing_fields": list(missing_fields),
        "predicted_class": predicted_class,
        "above_cutoff": above_cutoff,
        "inconclusive": inconclusive,
        "is_robust": is_robust,
        "classification_status": classification_status,
        "model_score": weighted_score,
        "weighted_score": weighted_score,
        "min_score": min_score,
        "max_score": max_score,
        "cutoff_crossing_share": cutoff_share,
        "frozen_threshold": threshold,
        "distance_to_threshold": weighted_score - threshold,
        "near_threshold": bool(inconclusive or abs(weighted_score - threshold) <= 0.05),
        "scenario_summary": scenario_meta,
        "heldout_metrics": _heldout_metrics_dict(meta),
        "control_heldout_metrics": _heldout_metrics_dict(control_meta),
        "control_model_name": control_meta["model_name"],
        "top_factors": factor_rows[:5],
        "all_shap_factors": factor_rows,
        "graph_features_used": graph_features_used,
        "neighbor_summary": neighbor_summary,
    }


def predict_profile(
    cleaned_row: dict,
    config_name: str,
    bundle: ArtifactBundle,
    model_mode: str = "control",
    include_explanations: bool = True,
) -> dict:
    """Run aligned prediction, exact model-specific TreeSHAP, and contextual neighbor lookup."""
    if config_name not in ("A", "B1", "B2"):
        raise ValueError(f"Unsupported config_name: {config_name!r}")
    if model_mode not in ("control", "1hop", "2hop"):
        raise ValueError(f"Unsupported model_mode: {model_mode!r}")

    if config_name == "A":
        missing_fields = [
            col for col in COHORT_A_FEATURES
            if col in OPTIONAL_SURVEY_FIELDS and cleaned_row.get(col) is None
        ]
        if missing_fields:
            return _predict_cohort_a_with_scenarios(
                cleaned_row=cleaned_row,
                missing_fields=missing_fields,
                bundle=bundle,
                model_mode=model_mode,
                include_explanations=include_explanations,
            )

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

    score = float(cb_model.predict_proba(X_row)[0, 1])
    threshold = float(meta["frozen_threshold"])
    above_cutoff = bool(score >= threshold)
    predicted_class = int(above_cutoff)

    if include_explanations:
        pool = Pool(X_row, cat_features=cat_cols)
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
    else:
        factor_rows = []
        neighbor_summary = None

    control_meta = bundle.metadata["models"][config_name]["control"]
    return {
        "dataset_config": config_name,
        "model_key": model_mode,
        "graph_mode": meta["graph_mode"],
        "model_name": meta["model_name"],
        "k": int(meta["k"]),
        "n_features": int(meta["n_features"]),
        "has_missing": False,
        "missing_fields": [],
        "predicted_class": predicted_class,
        "above_cutoff": above_cutoff,
        "inconclusive": False,
        "is_robust": True,
        "classification_status": "ABOVE CUTOFF" if above_cutoff else "BELOW CUTOFF",
        "model_score": score,
        "weighted_score": score,
        "min_score": score,
        "max_score": score,
        "cutoff_crossing_share": 1.0 if above_cutoff else 0.0,
        "frozen_threshold": threshold,
        "distance_to_threshold": score - threshold,
        "near_threshold": abs(score - threshold) <= 0.05,
        "scenario_summary": None,
        "heldout_metrics": _heldout_metrics_dict(meta),
        "control_heldout_metrics": _heldout_metrics_dict(control_meta),
        "control_model_name": control_meta["model_name"],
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
        res = predict_profile(
            cleaned_row,
            config_name,
            bundle,
            model_mode=mode_key,
            include_explanations=False,
        )
        if res["has_missing"]:
            is_exact = res["scenario_summary"]["sampling_method"] == "exact_cartesian"
            if res["inconclusive"]:
                pattern_str = "INCONCLUSIVE / CUTOFF-SENSITIVE"
            elif is_exact:
                pattern_str = f"{res['classification_status']} (ROBUST — ALL COMBINATIONS)"
            else:
                pattern_str = f"{res['classification_status']} (CONSISTENT IN 64 SAMPLED)"
            rows.append(
                {
                    "model_key": mode_key,
                    "Model": res["graph_mode"],
                    "Graph k": str(res["k"]) if res["k"] > 0 else "—",
                    "Features": res["n_features"],
                    "Weighted Score": round(res["weighted_score"], 4),
                    "Score Range": f"{res['min_score']:.4f}–{res['max_score']:.4f}",
                    "Frozen Cutoff": round(res["frozen_threshold"], 4),
                    "Pattern": pattern_str,
                    "Held-Out Test AP": round(res["heldout_metrics"]["test_ap"], 4),
                }
            )
        else:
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
