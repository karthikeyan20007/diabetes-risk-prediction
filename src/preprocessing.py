"""Leakage-free preprocessing pipelines for Cohorts A, B1, and B2.

Requirements implemented (Page 4 of Diabetes_Project_Guide.pdf):
1. Fit numerical medians on training rows only.
2. Fit scaling on training rows only.
3. Preserve unknown categories explicitly (mapped to 'Unknown').
4. One-hot encode nominal fields for distance/linear calculations.
5. Preserve meaningful ordering for BRFSS age bands and ordinal scales.
6. Exclude identifiers and target columns (ColumnTransformer remainder='drop').
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


COHORT_A_CONTINUOUS = ["BMI", "MentHlth", "PhysHlth"]
COHORT_A_ORDINAL = ["Age", "GenHlth", "Education", "Income"]
COHORT_A_BINARY = [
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
COHORT_A_FEATURES = COHORT_A_BINARY + COHORT_A_CONTINUOUS + COHORT_A_ORDINAL

COHORT_B_NOMINAL = ["gender", "smoking_history"]
COHORT_B_BINARY = ["hypertension", "heart_disease"]
COHORT_B1_NUMERIC = ["age", "bmi"]
COHORT_B2_NUMERIC = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]

COHORT_B1_FEATURES = COHORT_B_NOMINAL + COHORT_B_BINARY + COHORT_B1_NUMERIC
COHORT_B2_FEATURES = COHORT_B_NOMINAL + COHORT_B_BINARY + COHORT_B2_NUMERIC


class ExplicitUnknownOneHotEncoder(BaseEstimator, TransformerMixin):
    """One-hot encoder that explicitly preserves an 'Unknown' category per feature.

    Any missing value (NaN/None) or category unseen during fit() is mapped to
    'Unknown' during transform(), ensuring unknown categories remain represented
    rather than collapsing to an all-zero vector.
    """

    def __init__(self, unknown_label: str = "Unknown"):
        self.unknown_label = unknown_label

    def fit(self, X, y=None):
        df = pd.DataFrame(X).copy()
        self.feature_names_in_ = np.asarray(
            [str(c) for c in getattr(X, "columns", range(df.shape[1]))], dtype=object
        )
        categories = []
        self.known_sets_ = []

        for col in df.columns:
            cleaned = df[col].dropna().astype(str)
            seen = sorted(cleaned.unique().tolist())
            self.known_sets_.append(set(seen))
            if self.unknown_label not in seen:
                seen.append(self.unknown_label)
            categories.append(seen)

        self.encoder_ = OneHotEncoder(
            categories=categories,
            handle_unknown="error",
            sparse_output=False,
        )
        mapped = self._map_unknowns(df)
        self.encoder_.fit(mapped)
        return self

    def _map_unknowns(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for idx, col in enumerate(df.columns):
            known = self.known_sets_[idx]
            series = df[col]
            out[col] = np.where(
                series.isna(),
                self.unknown_label,
                np.where(series.astype(str).isin(known), series.astype(str), self.unknown_label),
            )
        return out

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        mapped = self._map_unknowns(df)
        return self.encoder_.transform(mapped)

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.feature_names_in_
        return self.encoder_.get_feature_names_out(names)


def build_preprocessor_a(scale_binary: bool = False) -> ColumnTransformer:
    """Build preprocessing pipeline for Cohort A (preserving ordered bands)."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    if scale_binary:
        binary_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        binary_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )

    return ColumnTransformer(
        transformers=[
            ("continuous", numeric_pipe, COHORT_A_CONTINUOUS),
            ("ordinal", numeric_pipe, COHORT_A_ORDINAL),
            ("binary", binary_pipe, COHORT_A_BINARY),
        ],
        remainder="drop",
    )


def build_preprocessor_b(feature_set: str = "B1") -> ColumnTransformer:
    """Build preprocessing pipeline for Cohort B ('B1' non-lab or 'B2' all 8 features)."""
    if feature_set == "B1":
        num_cols = COHORT_B1_NUMERIC
    elif feature_set == "B2":
        num_cols = COHORT_B2_NUMERIC
    else:
        raise ValueError(f"feature_set must be 'B1' or 'B2', got {feature_set!r}")

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    binary_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    nominal_pipe = Pipeline(
        steps=[
            ("ohe", ExplicitUnknownOneHotEncoder(unknown_label="Unknown")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, num_cols),
            ("binary", binary_pipe, COHORT_B_BINARY),
            ("nominal", nominal_pipe, COHORT_B_NOMINAL),
        ],
        remainder="drop",
    )


def fit_and_save_preprocessor(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    preprocessor: ColumnTransformer,
    save_path: Path,
) -> dict:
    """Fit preprocessor strictly on training rows and persist with joblib.

    Note: When called on all development rows, the resulting artifact must ONLY
    be used for final model refitting after hyperparameter/model selection,
    never during inner cross-validation.
    """
    preprocessor.fit(train_df[feature_cols])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, save_path)

    feature_names_out = preprocessor.get_feature_names_out().tolist()
    return {
        "saved_model_path": str(save_path),
        "n_train_rows_fitted": int(len(train_df)),
        "n_input_features": int(len(feature_cols)),
        "n_output_features": int(len(feature_names_out)),
        "output_features": ", ".join(feature_names_out),
    }


def _extract_numeric_scaler(preprocessor: ColumnTransformer, transformer_name: str):
    """Return the fitted StandardScaler inside a named pipeline transformer."""
    pipe = preprocessor.named_transformers_[transformer_name]
    return pipe.named_steps["scaler"]


def _extract_numeric_imputer(preprocessor: ColumnTransformer, transformer_name: str):
    """Return the fitted SimpleImputer inside a named pipeline transformer."""
    pipe = preprocessor.named_transformers_[transformer_name]
    return pipe.named_steps["imputer"]


def fit_and_audit_inner_fold_preprocessors(
    df_dev: pd.DataFrame,
    splits_dev: pd.DataFrame,
    feature_cols: list[str],
    builder_fn,
    config_name: str,
    numeric_transformer_name: str,
    numeric_check_cols: list[str],
    fold_models_dir: Path,
    full_dev_preprocessor_path: Path | None = None,
    n_inner_folds: int = 3,
) -> tuple[list[dict], pd.DataFrame]:
    """Fit an independent preprocessor for each inner CV fold and verify zero leakage.

    For each inner fold k:
    - Fits medians, scaling, and categorical encoding ONLY on dev_tune_fold != k.
    - Transforms both fold-train and fold-val rows using that fitted transformer.
    - Asserts zero group/row overlap and verifies fitted statistics match
      the fold's training rows alone (and differ from full-dev statistics).
    """
    if not df_dev["orig_row_id"].equals(splits_dev["orig_row_id"]):
        raise AssertionError("Row alignment mismatch between df_dev and splits_dev.")

    fold_models_dir.mkdir(parents=True, exist_ok=True)
    full_dev_mean = None
    if full_dev_preprocessor_path is not None and full_dev_preprocessor_path.is_file():
        full_dev_prep = joblib.load(full_dev_preprocessor_path)
        full_dev_mean = _extract_numeric_scaler(full_dev_prep, numeric_transformer_name).mean_

    audit_rows = []
    fitted_means = []

    for k in range(n_inner_folds):
        train_mask = (splits_dev["dev_tune_fold"] != k).values
        val_mask = (splits_dev["dev_tune_fold"] == k).values

        train_df = df_dev.loc[train_mask]
        val_df = df_dev.loc[val_mask]
        train_groups = set(splits_dev.loc[train_mask, "profile_group_hash"].tolist())
        val_groups = set(splits_dev.loc[val_mask, "profile_group_hash"].tolist())

        # 1. Verify zero row or profile-group overlap between fold-train and fold-val.
        assert len(set(train_df["orig_row_id"]).intersection(set(val_df["orig_row_id"]))) == 0
        assert len(train_groups.intersection(val_groups)) == 0

        # 2. Fit fresh preprocessor strictly on fold training rows.
        fold_prep = builder_fn()
        fold_prep.fit(train_df[feature_cols])

        # 3. Transform fold training and validation rows without refitting.
        X_train_t = fold_prep.transform(train_df[feature_cols])
        X_val_t = fold_prep.transform(val_df[feature_cols])
        assert X_train_t.shape[0] == len(train_df)
        assert X_val_t.shape[0] == len(val_df)
        assert X_train_t.shape[1] == X_val_t.shape[1]
        assert not np.isnan(X_train_t).any()
        assert not np.isnan(X_val_t).any()

        # 4. Automated leakage assertions: scaler & imputer must match train_df ONLY.
        scaler = _extract_numeric_scaler(fold_prep, numeric_transformer_name)
        imputer = _extract_numeric_imputer(fold_prep, numeric_transformer_name)

        expected_medians = train_df[numeric_check_cols].median().to_numpy(dtype=float)
        expected_means = train_df[numeric_check_cols].mean().to_numpy(dtype=float)
        expected_stds = train_df[numeric_check_cols].std(ddof=0).to_numpy(dtype=float)

        assert int(scaler.n_samples_seen_) == len(train_df), (
            f"Expected scaler n_samples_seen_={len(train_df)}, got {scaler.n_samples_seen_}"
        )
        assert np.allclose(imputer.statistics_, expected_medians, rtol=1e-9, atol=1e-9)
        assert np.allclose(scaler.mean_, expected_means, rtol=1e-9, atol=1e-9)
        assert np.allclose(scaler.scale_, expected_stds, rtol=1e-9, atol=1e-9)

        differs_from_full_dev = True
        if full_dev_mean is not None:
            differs_from_full_dev = not np.allclose(scaler.mean_, full_dev_mean, rtol=1e-12, atol=1e-12)
            assert differs_from_full_dev, (
                f"{config_name} fold {k} scaler mean unexpectedly matched full-dev mean!"
            )

        save_path = fold_models_dir / f"preprocessor_{config_name}_fold{k}.joblib"
        joblib.dump(fold_prep, save_path)

        fitted_means.append(scaler.mean_.copy())
        audit_rows.append(
            {
                "config": config_name,
                "inner_fold": k,
                "n_fold_train_rows": int(len(train_df)),
                "n_fold_val_rows": int(len(val_df)),
                "n_output_features": int(X_val_t.shape[1]),
                "scaler_n_samples_seen": int(scaler.n_samples_seen_),
                "first_col_train_mean": round(float(scaler.mean_[0]), 6),
                "first_col_train_std": round(float(scaler.scale_[0]), 6),
                "first_col_train_median": round(float(imputer.statistics_[0]), 6),
                "differs_from_full_dev": bool(differs_from_full_dev),
                "zero_group_overlap": True,
                "saved_fold_preprocessor": str(save_path),
            }
        )

    # 5. Assert all inner folds have independent fitted parameters from one another.
    for i in range(n_inner_folds):
        for j in range(i + 1, n_inner_folds):
            assert not np.allclose(fitted_means[i], fitted_means[j], rtol=1e-12, atol=1e-12), (
                f"{config_name} folds {i} and {j} produced identical means!"
            )

    return audit_rows, pd.DataFrame(audit_rows)

