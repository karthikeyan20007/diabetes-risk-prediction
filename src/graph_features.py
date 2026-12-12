"""Compute leakage-free 1-hop and 2-hop neighborhood summary features.

Follows Page 6 of Diabetes_Project_Guide.pdf:
- One-hop summaries: mean neighbor BMI, neighbor hypertension proportion,
  mean neighbor distance over the k nearest training neighbors.
- Two-hop summaries: equivalent summaries over the unique union of one-hop
  and two-hop training neighbors (excluding the query node itself).
- Uses predictor values from reference nodes ONLY (never target labels).
"""

import time
import numpy as np
import pandas as pd


ONE_HOP_COLS = [
    "graph_1hop_mean_bmi",
    "graph_1hop_htn_share",
    "graph_1hop_mean_dist",
]

TWO_HOP_COLS = [
    "graph_2hop_mean_bmi",
    "graph_2hop_htn_share",
    "graph_2hop_mean_dist",
]


def compute_one_hop_summaries(
    nbr_indices: np.ndarray,
    nbr_dists: np.ndarray,
    ref_bmi: np.ndarray,
    ref_htn: np.ndarray,
) -> pd.DataFrame:
    """Compute 1-hop mean BMI, hypertension share, and mean neighbor distance."""
    mean_bmi = ref_bmi[nbr_indices].mean(axis=1)
    htn_share = ref_htn[nbr_indices].mean(axis=1)
    mean_dist = nbr_dists.mean(axis=1)

    return pd.DataFrame(
        {
            "graph_1hop_mean_bmi": mean_bmi.astype(np.float32),
            "graph_1hop_htn_share": htn_share.astype(np.float32),
            "graph_1hop_mean_dist": mean_dist.astype(np.float32),
        }
    )


def compute_two_hop_summaries(
    X_query: np.ndarray,
    X_ref: np.ndarray,
    q_nbr_indices: np.ndarray,
    ref_nbr_indices: np.ndarray,
    ref_bmi: np.ndarray,
    ref_htn: np.ndarray,
    exclude_self: bool,
) -> pd.DataFrame:
    """Compute summaries over the unique union of 1-hop and 2-hop neighbors.

    For query i:
    - Takes 1-hop neighbors N1(i) and each neighbor's stored training neighbors N_ref(u).
    - Forms unique union U2(i) = (N1(i) U union_{u in N1(i)} N_ref(u)) \\ {i}.
    - Computes mean BMI, hypertension share, and mean Euclidean distance from query i
      to all nodes in U2(i).
    """
    n_queries = len(X_query)
    out_bmi = np.empty(n_queries, dtype=np.float32)
    out_htn = np.empty(n_queries, dtype=np.float32)
    out_dist = np.empty(n_queries, dtype=np.float32)

    for i in range(n_queries):
        n1 = q_nbr_indices[i]
        n2_raw = ref_nbr_indices[n1].ravel()
        union_ids = np.unique(np.concatenate((n1, n2_raw)))
        if exclude_self:
            union_ids = union_ids[union_ids != i]

        out_bmi[i] = ref_bmi[union_ids].mean()
        out_htn[i] = ref_htn[union_ids].mean()
        diff = X_ref[union_ids] - X_query[i]
        out_dist[i] = np.sqrt((diff * diff).sum(axis=1)).mean()

    return pd.DataFrame(
        {
            "graph_2hop_mean_bmi": out_bmi,
            "graph_2hop_htn_share": out_htn,
            "graph_2hop_mean_dist": out_dist,
        }
    )


def extract_graph_feature_frames(graph_bundle: dict) -> dict:
    """Extract 1-hop and 2-hop DataFrames for both reference and query nodes."""
    t0 = time.perf_counter()

    ref_1hop = compute_one_hop_summaries(
        graph_bundle["ref_nbrs"],
        graph_bundle["ref_dists"],
        graph_bundle["ref_bmi"],
        graph_bundle["ref_htn"],
    )
    query_1hop = compute_one_hop_summaries(
        graph_bundle["query_nbrs"],
        graph_bundle["query_dists"],
        graph_bundle["ref_bmi"],
        graph_bundle["ref_htn"],
    )
    t_1hop = time.perf_counter() - t0

    t1 = time.perf_counter()
    ref_2hop = compute_two_hop_summaries(
        X_query=graph_bundle["X_ref"],
        X_ref=graph_bundle["X_ref"],
        q_nbr_indices=graph_bundle["ref_nbrs"],
        ref_nbr_indices=graph_bundle["ref_nbrs"],
        ref_bmi=graph_bundle["ref_bmi"],
        ref_htn=graph_bundle["ref_htn"],
        exclude_self=True,
    )
    query_2hop = compute_two_hop_summaries(
        X_query=graph_bundle["X_query"],
        X_ref=graph_bundle["X_ref"],
        q_nbr_indices=graph_bundle["query_nbrs"],
        ref_nbr_indices=graph_bundle["ref_nbrs"],
        ref_bmi=graph_bundle["ref_bmi"],
        ref_htn=graph_bundle["ref_htn"],
        exclude_self=False,
    )
    t_2hop = time.perf_counter() - t1

    for df_g in (ref_1hop, query_1hop, ref_2hop, query_2hop):
        assert not df_g.isna().any().any(), "NaN generated in graph summary features!"

    return {
        "ref_1hop": ref_1hop,
        "query_1hop": query_1hop,
        "ref_2hop": ref_2hop,
        "query_2hop": query_2hop,
        "one_hop_sec": float(t_1hop),
        "two_hop_sec": float(t_2hop),
    }
