# svrfl/free_rider_detector.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch


ClientResult = Dict[str, Any]
StateDict = Dict[str, torch.Tensor]


# ============================================================
# Basic extraction helpers
# ============================================================

def extract_client_id(client_result: ClientResult) -> int:
    if "client_id" not in client_result:
        raise KeyError("client_result missing key: 'client_id'")
    return int(client_result["client_id"])


def extract_updated_state(client_result: ClientResult) -> StateDict:
    if "updated_state_dict" not in client_result:
        raise KeyError("client_result missing key: 'updated_state_dict'")
    return client_result["updated_state_dict"]


def client_results_to_id_map(client_results: Sequence[ClientResult]) -> Dict[int, ClientResult]:
    out: Dict[int, ClientResult] = {}
    for r in client_results:
        cid = extract_client_id(r)
        if cid in out:
            raise ValueError(f"Duplicate client_id found in client_results: {cid}")
        out[cid] = r
    return out


def extract_client_ids(client_results: Sequence[ClientResult]) -> List[int]:
    return [extract_client_id(r) for r in client_results]


# ============================================================
# Tensor / state_dict helpers
# ============================================================

def flatten_state_dict(state_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """
    Flatten a state_dict into one 1D float tensor on CPU.
    """
    if len(state_dict) == 0:
        return torch.tensor([], dtype=torch.float32)

    return torch.cat(
        [v.reshape(-1).float().cpu() for v in state_dict.values()],
        dim=0,
    )


def l2_norm_state_dict(state_dict: Mapping[str, torch.Tensor]) -> float:
    flat = flatten_state_dict(state_dict)
    if flat.numel() == 0:
        return 0.0
    return float(torch.norm(flat, p=2).item())


def cosine_similarity_state_dicts(
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
    eps: float = 1e-12,
) -> float:
    """
    Cosine similarity between two state_dicts.
    """
    fa = flatten_state_dict(a)
    fb = flatten_state_dict(b)

    if fa.numel() == 0 or fb.numel() == 0:
        return 0.0

    na = torch.norm(fa, p=2)
    nb = torch.norm(fb, p=2)

    if na.item() < eps or nb.item() < eps:
        return 0.0

    cos = torch.dot(fa, fb) / (na * nb + eps)
    return float(cos.item())


def cosine_distance_state_dicts(
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
    eps: float = 1e-12,
) -> float:
    """
    Cosine distance = 1 - cosine similarity.
    """
    cos = cosine_similarity_state_dicts(a, b, eps=eps)
    return float(1.0 - cos)


# ============================================================
# Feature computation
# ============================================================

def compute_cosine_distances_to_global(
    client_results: Sequence[ClientResult],
    global_state_dict: Mapping[str, torch.Tensor],
    eps: float = 1e-12,
) -> Dict[int, float]:
    """
    Compute cosine distance between each client's updated local model
    and the current global model.

    This is aligned with your project structure:
        - use attacked / final uploaded updated_state_dict
        - compare directly against current round's global_state_dict
    """
    distances: Dict[int, float] = {}
    global_flat = flatten_state_dict(global_state_dict)
    global_norm = torch.norm(global_flat, p=2)

    for result in client_results:
        cid = extract_client_id(result)
        local_state = extract_updated_state(result)
        local_flat = flatten_state_dict(local_state)
        local_norm = torch.norm(local_flat, p=2)
        if (
            local_flat.numel() == 0
            or global_flat.numel() == 0
            or local_norm.item() < eps
            or global_norm.item() < eps
        ):
            cosine_similarity = 0.0
        else:
            cosine_similarity = float(
                (torch.dot(local_flat, global_flat) / (local_norm * global_norm + eps)).item()
            )
        dist = float(1.0 - cosine_similarity)
        distances[cid] = float(dist)

    return distances


def compute_feature_values(
    client_results: Sequence[ClientResult],
    global_state_dict: Mapping[str, torch.Tensor],
    shapley_dict: Mapping[int, float],
    eps: float = 1e-12,
    distance_power: float = 2.0,
    abs_shapley: bool = True,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """
    Compute free-rider detection feature values.

    Default feature:
        d_i = |sv_i| / (cosine_distance_i ^ distance_power + eps)

    By default this matches the common SVRFL-style usage where:
        - numerator uses absolute shapley magnitude
        - denominator uses squared cosine distance

    Returns:
        feature_values, cosine_distances
    """
    if distance_power <= 0:
        raise ValueError("distance_power must be positive.")

    cosine_distances = compute_cosine_distances_to_global(
        client_results=client_results,
        global_state_dict=global_state_dict,
        eps=eps,
    )

    feature_values: Dict[int, float] = {}

    for result in client_results:
        cid = extract_client_id(result)

        if cid not in shapley_dict:
            raise KeyError(f"client_id {cid} missing from shapley_dict")

        sv = float(shapley_dict[cid])
        numerator = abs(sv) if abs_shapley else sv

        dist = float(cosine_distances[cid])
        denominator = float((dist ** distance_power) + eps)

        feature = float(numerator / denominator)
        feature_values[cid] = feature

    return feature_values, cosine_distances


# ============================================================
# Simple 1D KMeans (k=2) to avoid extra dependency
# ============================================================

def _initialize_centroids_1d(values: List[float]) -> List[float]:
    """
    Deterministic initialization for 1D k=2 clustering:
        [min_value, max_value]
    """
    if len(values) == 0:
        raise ValueError("values is empty.")
    return [float(min(values)), float(max(values))]


def _assign_clusters_1d(values: List[float], centroids: List[float]) -> List[int]:
    """
    Assign each value to nearest centroid.
    """
    labels: List[int] = []
    for x in values:
        d0 = abs(x - centroids[0])
        d1 = abs(x - centroids[1])
        labels.append(0 if d0 <= d1 else 1)
    return labels


def _update_centroids_1d(
    values: List[float],
    labels: List[int],
    old_centroids: List[float],
) -> List[float]:
    """
    Update centroid for each cluster.
    If a cluster is empty, keep its old centroid.
    """
    cluster0 = [x for x, y in zip(values, labels) if y == 0]
    cluster1 = [x for x, y in zip(values, labels) if y == 1]

    c0 = float(sum(cluster0) / len(cluster0)) if len(cluster0) > 0 else float(old_centroids[0])
    c1 = float(sum(cluster1) / len(cluster1)) if len(cluster1) > 0 else float(old_centroids[1])

    return [c0, c1]


def kmeans_1d_two_clusters(
    value_dict: Mapping[int, float],
    max_iter: int = 100,
    tol: float = 1e-8,
) -> Dict[str, Any]:
    """
    Run simple 1D KMeans with k=2.

    Input:
        value_dict = {client_id: feature_value}

    Returns:
        {
            "client_ids": [...],
            "values": [...],
            "labels": {cid: 0/1},
            "centroids": [c0, c1],
            "cluster_to_client_ids": {0: [...], 1: [...]}
        }
    """
    if len(value_dict) == 0:
        raise ValueError("value_dict is empty.")

    client_ids = list(value_dict.keys())
    values = [float(value_dict[cid]) for cid in client_ids]

    if len(values) == 1:
        cid = client_ids[0]
        only_val = values[0]
        return {
            "client_ids": client_ids,
            "values": values,
            "labels": {cid: 0},
            "centroids": [float(only_val), float(only_val)],
            "cluster_to_client_ids": {0: [cid], 1: []},
        }

    centroids = _initialize_centroids_1d(values)

    for _ in range(max_iter):
        labels_list = _assign_clusters_1d(values, centroids)
        new_centroids = _update_centroids_1d(values, labels_list, centroids)

        shift = max(abs(new_centroids[0] - centroids[0]), abs(new_centroids[1] - centroids[1]))
        centroids = new_centroids

        if shift <= tol:
            break

    labels = {cid: int(label) for cid, label in zip(client_ids, labels_list)}

    cluster_to_client_ids = {0: [], 1: []}
    for cid, label in labels.items():
        cluster_to_client_ids[label].append(cid)

    return {
        "client_ids": client_ids,
        "values": values,
        "labels": labels,
        "centroids": [float(centroids[0]), float(centroids[1])],
        "cluster_to_client_ids": cluster_to_client_ids,
    }


# ============================================================
# Free-rider decision rule
# ============================================================

def decide_free_rider_cluster(
    centroids: Sequence[float],
    h: float = 100.0,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """
    Decide whether free-rider detection is triggered.

    Rule:
        If max_centroid > h * min_centroid, then trigger.
        The larger-centroid cluster is treated as free-rider cluster.

    Returns:
        {
            "triggered": bool,
            "free_rider_cluster": Optional[int],
            "max_centroid": float,
            "min_centroid": float,
            "ratio": float,
        }
    """
    if len(centroids) != 2:
        raise ValueError("centroids must contain exactly 2 values.")

    c0 = float(centroids[0])
    c1 = float(centroids[1])

    if c0 >= c1:
        max_cluster = 0
        max_centroid = c0
        min_cluster = 1
        min_centroid = c1
    else:
        max_cluster = 1
        max_centroid = c1
        min_cluster = 0
        min_centroid = c0

    ratio = float(max_centroid / (min_centroid + eps))
    triggered = bool(max_centroid > h * (min_centroid + eps))

    return {
        "triggered": triggered,
        "free_rider_cluster": int(max_cluster) if triggered else None,
        "max_centroid": float(max_centroid),
        "min_centroid": float(min_centroid),
        "ratio": float(ratio),
        "larger_cluster": int(max_cluster),
        "smaller_cluster": int(min_cluster),
    }


# ============================================================
# Full detector API
# ============================================================

def detect_free_riders(
    client_results: Sequence[ClientResult],
    global_state_dict: Mapping[str, torch.Tensor],
    shapley_dict: Mapping[int, float],
    h: float = 200.0,
    eps: float = 1e-12,
    distance_power: float = 2.0,
    abs_shapley: bool = True,
    kmeans_max_iter: int = 100,
    kmeans_tol: float = 1e-8,
) -> Dict[str, Any]:
    """
    Detect free-rider clients for the current round.

    Inputs are fully aligned with current project:
        - client_results: one-round selected client results
        - global_state_dict: current round's global model BEFORE aggregation
        - shapley_dict: one-round estimated shapley values

    Returns a structured detector result that can be inserted directly
    into round_record or logger output.
    """
    client_results = list(client_results)

    if len(client_results) == 0:
        return {
            "triggered": False,
            "suspected_free_riders": [],
            "feature_values": {},
            "cosine_distances": {},
            "cluster_labels": {},
            "cluster_centroids": [],
            "cluster_to_client_ids": {0: [], 1: []},
            "decision": None,
        }

    feature_values, cosine_distances = compute_feature_values(
        client_results=client_results,
        global_state_dict=global_state_dict,
        shapley_dict=shapley_dict,
        eps=eps,
        distance_power=distance_power,
        abs_shapley=abs_shapley,
    )

    detector_denominators = {
        int(cid): float(float(distance) ** distance_power + eps)
        for cid, distance in cosine_distances.items()
    }
    distance_floor_hits = {
        int(cid): bool(abs(float(distance) ** distance_power) <= eps)
        for cid, distance in cosine_distances.items()
    }
    finite_flags = {
        int(cid): bool(
            math.isfinite(float(feature_values[cid]))
            and math.isfinite(float(cosine_distances[cid]))
            and math.isfinite(float(detector_denominators[cid]))
        )
        for cid in feature_values
    }
    non_finite_client_ids = sorted(cid for cid, finite in finite_flags.items() if not finite)
    if non_finite_client_ids:
        details = {
            cid: {
                "feature": feature_values[cid],
                "cosine_distance": cosine_distances[cid],
                "detector_denominator": detector_denominators[cid],
            }
            for cid in non_finite_client_ids
        }
        raise ValueError(
            "Non-finite SVRFL detector values for client_ids="
            f"{non_finite_client_ids}: {details}"
        )

    kmeans_result = kmeans_1d_two_clusters(
        value_dict=feature_values,
        max_iter=kmeans_max_iter,
        tol=kmeans_tol,
    )

    centroids = kmeans_result["centroids"]
    labels = kmeans_result["labels"]
    cluster_to_client_ids = kmeans_result["cluster_to_client_ids"]

    decision = decide_free_rider_cluster(
        centroids=centroids,
        h=h,
        eps=eps,
    )

    suspected_free_riders: List[int] = []
    if decision["triggered"]:
        fr_cluster = decision["free_rider_cluster"]
        suspected_free_riders = list(cluster_to_client_ids.get(fr_cluster, []))

    result = {
        "triggered": bool(decision["triggered"]),
        "suspected_free_riders": sorted(suspected_free_riders),
        "feature_values": {int(k): float(v) for k, v in feature_values.items()},
        "cosine_distances": {int(k): float(v) for k, v in cosine_distances.items()},
        "detector_denominators": detector_denominators,
        "distance_floor_hits": distance_floor_hits,
        "finite_flags": finite_flags,
        "cluster_labels": {int(k): int(v) for k, v in labels.items()},
        "cluster_centroids": [float(c) for c in centroids],
        "cluster_to_client_ids": {
            0: list(cluster_to_client_ids.get(0, [])),
            1: list(cluster_to_client_ids.get(1, [])),
        },
        "decision": decision,
        "params": {
            "h": float(h),
            "eps": float(eps),
            "distance_power": float(distance_power),
            "abs_shapley": bool(abs_shapley),
            "kmeans_max_iter": int(kmeans_max_iter),
            "kmeans_tol": float(kmeans_tol),
        },
    }
    return result


# ============================================================
# Small helpers for logging / debugging
# ============================================================

def summarize_detector_result(detector_result: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Compact summary for logging.
    """
    suspected = list(detector_result.get("suspected_free_riders", []))
    centroids = list(detector_result.get("cluster_centroids", []))
    decision = detector_result.get("decision", None)

    ratio = None
    if isinstance(decision, dict):
        ratio = decision.get("ratio", None)

    return {
        "triggered": bool(detector_result.get("triggered", False)),
        "num_suspected_free_riders": int(len(suspected)),
        "suspected_free_riders": suspected,
        "cluster_centroids": centroids,
        "ratio": ratio,
    }


def get_detector_sorted_features(
    detector_result: Mapping[str, Any],
    descending: bool = True,
) -> List[Tuple[int, float]]:
    """
    Return feature values sorted by value.
    """
    feature_values = detector_result.get("feature_values", {})
    items = [(int(k), float(v)) for k, v in feature_values.items()]
    items.sort(key=lambda x: x[1], reverse=descending)
    return items
