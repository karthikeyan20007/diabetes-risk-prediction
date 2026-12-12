"""Leakage-free k-NN similarity graph construction for Cohorts A and B.

Follows Page 6 of Diabetes_Project_Guide.pdf:
- Cohort A graph uses scaled BMI, scaled Age band, PhysActivity, HighBP, HighChol.
- Cohort B graph uses scaled age, scaled bmi, hypertension, heart_disease, and
  explicitly unknown-preserved one-hot encoded smoking_history (shared identically
  between B1 and B2 so lab features never enter the graph).
- Reference nodes come strictly from the active training/development split.
- Validation and test observations act strictly as query nodes.
"""

import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import ExplicitUnknownOneHotEncoder


GRAPH_A_CONTINUOUS_ORDINAL = ["BMI", "Age"]
GRAPH_A_BINARY = ["PhysActivity", "HighBP", "HighChol"]
GRAPH_A_FEATURES = GRAPH_A_CONTINUOUS_ORDINAL + GRAPH_A_BINARY

GRAPH_B_CONTINUOUS = ["age", "bmi"]
GRAPH_B_BINARY = ["hypertension", "heart_disease"]
GRAPH_B_NOMINAL = ["smoking_history"]
GRAPH_B_FEATURES = GRAPH_B_CONTINUOUS + GRAPH_B_BINARY + GRAPH_B_NOMINAL


def build_graph_preprocessor(cohort_family: str) -> ColumnTransformer:
    """Build fold-specific graph feature scaler/encoder (equal weight = 1.0 per output)."""
    if cohort_family == "A":
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        bin_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
        return ColumnTransformer(
            transformers=[
                ("scaled_num_ord", num_pipe, GRAPH_A_CONTINUOUS_ORDINAL),
                ("binary", bin_pipe, GRAPH_A_BINARY),
            ],
            remainder="drop",
        )

    if cohort_family == "B":
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        bin_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
        nom_pipe = Pipeline(steps=[("ohe", ExplicitUnknownOneHotEncoder(unknown_label="Unknown"))])
        return ColumnTransformer(
            transformers=[
                ("scaled_num", num_pipe, GRAPH_B_CONTINUOUS),
                ("binary", bin_pipe, GRAPH_B_BINARY),
                ("nominal", nom_pipe, GRAPH_B_NOMINAL),
            ],
            remainder="drop",
        )

    raise ValueError(f"cohort_family must be 'A' or 'B', got {cohort_family!r}")


def describe_graph_weights(cohort_family: str, feature_names_out: list[str]) -> str:
    """Return a clear documentation string of graph fields, scaling, and weights."""
    if cohort_family == "A":
        return (
            "BMI (StandardScaler, w=1.0); Age band (StandardScaler, w=1.0); "
            "PhysActivity (0/1, w=1.0); HighBP (0/1, w=1.0); HighChol (0/1, w=1.0)"
        )
    return (
        "age (StandardScaler, w=1.0); bmi (StandardScaler, w=1.0); "
        "hypertension (0/1, w=1.0); heart_disease (0/1, w=1.0); "
        f"smoking_history (ExplicitUnknown OneHot, w=1.0 per level: {len(feature_names_out) - 4} cols)"
    )


def _batched_kneighbors(
    nn_index: NearestNeighbors,
    X_query: np.ndarray,
    n_neighbors: int,
    batch_size: int = 10000,
) -> tuple[np.ndarray, np.ndarray]:
    """Query k-NN in batches to keep memory bounded on ~200k records."""
    n_rows = len(X_query)
    dists_list = []
    idx_list = []
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        d_b, i_b = nn_index.kneighbors(X_query[start:end], n_neighbors=n_neighbors)
        dists_list.append(d_b.astype(np.float32))
        idx_list.append(i_b.astype(np.int32))
    return np.vstack(dists_list), np.vstack(idx_list)


def _exclude_self_neighbors(
    dists_kplus1: np.ndarray,
    idx_kplus1: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove each reference row from its own k+1 neighbor list by row ID."""
    n_rows = idx_kplus1.shape[0]
    out_dists = np.empty((n_rows, k), dtype=np.float32)
    out_idx = np.empty((n_rows, k), dtype=np.int32)

    for i in range(n_rows):
        row_idx = idx_kplus1[i]
        row_d = dists_kplus1[i]
        keep = row_idx != i
        kept_idx = row_idx[keep][:k]
        kept_d = row_d[keep][:k]
        out_idx[i] = kept_idx
        out_dists[i] = kept_d

    # Automated assertion: no training node appears in its own neighborhood.
    self_ids = np.arange(n_rows, dtype=np.int32)[:, None]
    assert not np.any(out_idx == self_ids), "Self-neighbor leaked into training graph!"
    return out_dists, out_idx


def build_fold_similarity_graph(
    ref_df: pd.DataFrame,
    query_df: pd.DataFrame,
    cohort_family: str,
    k: int,
    ref_row_ids: np.ndarray,
    query_row_ids: np.ndarray,
    batch_size: int = 10000,
) -> dict:
    """Build a k-NN graph strictly on ref_df and query both ref_df and query_df.

    Never uses target labels and strictly asserts zero overlap between reference
    node IDs and held-out validation/test query IDs.
    """
    assert len(set(ref_row_ids.tolist()).intersection(set(query_row_ids.tolist()))) == 0, (
        "Reference and validation/test query row IDs overlap!"
    )

    t0 = time.perf_counter()
    graph_cols = GRAPH_A_FEATURES if cohort_family == "A" else GRAPH_B_FEATURES
    bmi_col = "BMI" if cohort_family == "A" else "bmi"
    htn_col = "HighBP" if cohort_family == "A" else "hypertension"

    prep = build_graph_preprocessor(cohort_family)
    X_ref = prep.fit_transform(ref_df[graph_cols]).astype(np.float32)
    X_query = prep.transform(query_df[graph_cols]).astype(np.float32)

    # Raw (unscaled) predictor values from reference nodes for interpretable summaries.
    bmi_imputer = SimpleImputer(strategy="median")
    ref_bmi = bmi_imputer.fit_transform(ref_df[[bmi_col]]).ravel().astype(np.float32)
    htn_imputer = SimpleImputer(strategy="median")
    ref_htn = htn_imputer.fit_transform(ref_df[[htn_col]]).ravel().astype(np.float32)

    nn_index = NearestNeighbors(
        n_neighbors=k + 1,
        algorithm="kd_tree",
        metric="euclidean",
        n_jobs=-1,
    )
    nn_index.fit(X_ref)

    ref_d_raw, ref_i_raw = _batched_kneighbors(nn_index, X_ref, n_neighbors=k + 1, batch_size=batch_size)
    ref_dists, ref_nbrs = _exclude_self_neighbors(ref_d_raw, ref_i_raw, k=k)

    query_dists, query_nbrs = _batched_kneighbors(nn_index, X_query, n_neighbors=k, batch_size=batch_size)
    query_nbrs = query_nbrs.astype(np.int32)
    query_dists = query_dists.astype(np.float32)

    # Verify all returned neighbor indices point strictly inside [0, len(ref_df) - 1].
    assert np.all((ref_nbrs >= 0) & (ref_nbrs < len(ref_df)))
    assert np.all((query_nbrs >= 0) & (query_nbrs < len(ref_df)))

    build_sec = time.perf_counter() - t0
    feat_names = prep.get_feature_names_out().tolist()

    return {
        "cohort_family": cohort_family,
        "k": int(k),
        "n_ref_nodes": int(len(ref_df)),
        "n_query_nodes": int(len(query_df)),
        "n_graph_features": int(X_ref.shape[1]),
        "weights_doc": describe_graph_weights(cohort_family, feat_names),
        "X_ref": X_ref,
        "X_query": X_query,
        "ref_bmi": ref_bmi,
        "ref_htn": ref_htn,
        "ref_nbrs": ref_nbrs,
        "ref_dists": ref_dists,
        "query_nbrs": query_nbrs,
        "query_dists": query_dists,
        "build_sec": float(build_sec),
    }
