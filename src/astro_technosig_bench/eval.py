"""Phase 4 evaluation metrics: null-control check, paired Delta-z signal survival, and Top-K retrieval."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def paired_cosine_shift(orig_emb: np.ndarray, inj_emb: np.ndarray) -> np.ndarray:
    """Compute paired cosine distance 1 - cos(z(x_orig), z(x_inj)) for each cutout."""
    a = l2_normalize(orig_emb)
    b = l2_normalize(inj_emb)
    cos = np.clip(np.sum(a * b, axis=1), -1.0, 1.0)
    return 1.0 - cos


def score_knn_cosine(
    ref_emb: np.ndarray,
    query_emb: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """Mean cosine distance to k nearest neighbors in L2-normalized reference pool."""
    ref_n = l2_normalize(ref_emb)
    qry_n = l2_normalize(query_emb)
    nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute")
    nn.fit(ref_n)
    dists, _ = nn.kneighbors(qry_n, return_distance=True)
    return dists.mean(axis=1)


def score_isolation_forest(
    ref_emb: np.ndarray,
    query_emb: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Anomaly score (higher = more anomalous) from IsolationForest fitted on reference pool."""
    ref_n = l2_normalize(ref_emb)
    qry_n = l2_normalize(query_emb)
    iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)
    iso.fit(ref_n)
    # decision_function is higher for inliers -> negate so higher = more anomalous
    return -iso.decision_function(qry_n)


def compute_retrieval_metrics(
    bg_scores: np.ndarray,
    inj_scores: np.ndarray,
    fpr_targets: tuple[float, ...] = (0.05, 0.10),
    top_k_list: tuple[int, ...] = (25, 50, 100),
) -> dict[str, float]:
    """Compute AUROC, TPR@FPR, and Recall@Top-K (when bg + inj are ranked jointly)."""
    y_true = np.concatenate([np.zeros(len(bg_scores), dtype=int), np.ones(len(inj_scores), dtype=int)])
    y_score = np.concatenate([bg_scores, inj_scores])

    out: dict[str, float] = {
        "auroc": float(roc_auc_score(y_true, y_score)),
    }
    for fpr in fpr_targets:
        thresh = float(np.quantile(bg_scores, 1.0 - fpr))
        tpr = float(np.mean(inj_scores > thresh))
        out[f"tpr_at_{int(fpr * 100)}pct_fpr"] = tpr

    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    n_pos = len(inj_scores)
    for k in top_k_list:
        out[f"recall_at_{k}"] = float(y_sorted[:k].sum() / n_pos)
    return out
