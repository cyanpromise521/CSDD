# utils/global_shapley_probe.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


FREE_RIDER_ATTACKS = {
    "dfr", "sdfr", "afr", "dfr_ns", "afr_ns", "rt_cm",
    "advanced_selfish_free_rider"
}


def _flatten_state(state: Mapping[str, torch.Tensor]) -> torch.Tensor:
    import torch

    chunks = [value.detach().reshape(-1).float().cpu() for value in state.values()]
    return torch.cat(chunks) if chunks else torch.empty(0)


def _cosine_states(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    eps: float = 1e-12,
) -> Optional[float]:
    import torch

    a, b = _flatten_state(left), _flatten_state(right)
    if a.numel() == 0 or b.numel() == 0:
        return None
    denom = float(torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b))
    if denom <= eps:
        return None
    return float(torch.dot(a, b).item() / denom)


def _to_int_key_dict(obj: Any) -> Dict[int, Any]:
    """
    Convert dict keys from str/int to int when possible.
    """
    if not isinstance(obj, Mapping):
        return {}

    out: Dict[int, Any] = {}
    for k, v in obj.items():
        try:
            out[int(k)] = v
        except Exception:
            continue
    return out


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        val = float(x)
        if math.isnan(val) or math.isinf(val):
            return default
        return val
    except Exception:
        return default


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return default
        return int(x)
    except Exception:
        return default


def _infer_role(is_attacker: bool, attack_type: Optional[str]) -> str:
    if not is_attacker:
        return "benign"

    if attack_type is None:
        return "malicious"

    atk = str(attack_type).lower().strip()
    if atk in FREE_RIDER_ATTACKS:
        return "free_rider"

    return "poisoner"


def build_global_shapley_probe_rows(
    round_records: Sequence[Mapping[str, Any]],
    config: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Build one CSV-style row for each participating client in each SVRFL round.

    This function only reads existing records. It does not modify training,
    detection, aggregation, utility, or reputation.
    """
    import torch

    rows: List[Dict[str, Any]] = []

    config = config or {}
    exp_name = config.get("exp_name", None)
    seed = config.get("seed", None)
    global_attack_type = config.get("attack_type", None)

    for round_record in round_records:
        round_idx = _safe_int(round_record.get("round_idx", None), default=-1)

        svrfl_summary = round_record.get("svrfl_summary", None)
        if not isinstance(svrfl_summary, Mapping):
            continue
        if not bool(svrfl_summary.get("enabled", False)):
            continue

        attack_summary = round_record.get("attack_summary", {}) or {}
        attack_type = attack_summary.get("attack_type", global_attack_type)
        if attack_type is None:
            attack_type = global_attack_type

        selected_client_ids = set(
            int(x) for x in round_record.get("selected_client_ids", [])
        )
        malicious_client_ids = set(
            int(x) for x in round_record.get("malicious_client_ids", [])
        )
        client_result_map = {
            int(item["client_id"]): item
            for item in round_record.get("client_results", [])
            if isinstance(item, Mapping) and "client_id" in item
        }
        honest_deltas = [
            item.get("delta_state_dict", {})
            for cid, item in client_result_map.items()
            if cid not in malicious_client_ids
        ]
        honest_mean_delta: Optional[Dict[str, torch.Tensor]] = None
        if honest_deltas:
            keys = list(honest_deltas[0].keys())
            honest_mean_delta = {
                key: sum(delta[key].detach().float().cpu() for delta in honest_deltas)
                / float(len(honest_deltas))
                for key in keys
            }

        participating_client_ids = set(
            int(x) for x in svrfl_summary.get("participating_client_ids", [])
        )
        if not participating_client_ids:
            participating_client_ids = selected_client_ids

        # Prefer explicit raw field if you added it in server.py.
        # Fall back to old field for compatibility.
        raw_shapley = _to_int_key_dict(
            svrfl_summary.get(
                "raw_shapley_values",
                svrfl_summary.get("shapley_values", {}),
            )
        )

        detector_result = svrfl_summary.get("detector_result", {}) or {}
        feature_values = _to_int_key_dict(detector_result.get("feature_values", {}))
        cosine_distances = _to_int_key_dict(detector_result.get("cosine_distances", {}))

        suspected_free_riders = set(
            int(x) for x in detector_result.get("suspected_free_riders", [])
        )

        cluster_labels = _to_int_key_dict(detector_result.get("cluster_labels", {}))

        final_keep_client_ids = set(
            int(x) for x in svrfl_summary.get("final_keep_client_ids", [])
        )
        final_drop_client_ids = set(
            int(x) for x in svrfl_summary.get("final_drop_client_ids", [])
        )

        utility_process = svrfl_summary.get("utility_process_record", {}) or {}
        utility_record = utility_process.get("utility_record", {}) or {}
        aggregation_decision = utility_process.get("aggregation_decision", {}) or {}
        reputation_update = utility_process.get("reputation_update_record", {}) or {}

        effective_shapley = _to_int_key_dict(utility_record.get("effective_shapley", {}))
        utility_before = _to_int_key_dict(utility_record.get("before_scores", {}))
        utility_after = _to_int_key_dict(utility_record.get("after_scores", {}))

        aggregation_utility_scores = _to_int_key_dict(
            aggregation_decision.get("utility_scores", {})
        )

        reputation_before = _to_int_key_dict(reputation_update.get("before_scores", {}))
        reputation_after = _to_int_key_dict(reputation_update.get("after_scores", {}))

        # Use union of available ids to avoid dropping records if one field is missing.
        all_ids = set()
        all_ids.update(participating_client_ids)
        all_ids.update(raw_shapley.keys())
        all_ids.update(feature_values.keys())
        all_ids.update(cosine_distances.keys())

        for cid in sorted(all_ids):
            is_attacker = cid in malicious_client_ids
            role = _infer_role(is_attacker=is_attacker, attack_type=attack_type)

            raw_sv = _safe_float(raw_shapley.get(cid, None), default=0.0)
            eff_sv = effective_shapley.get(cid, None)
            eff_sv_float = None if eff_sv is None else _safe_float(eff_sv, default=0.0)
            client_result = client_result_map.get(cid, {})
            delta_state = client_result.get("delta_state_dict", {})
            upload_l2 = None
            cosine_to_honest_mean = None
            if isinstance(delta_state, Mapping) and delta_state:
                upload_l2 = float(torch.linalg.vector_norm(_flatten_state(delta_state)).item())
                if honest_mean_delta is not None:
                    cosine_to_honest_mean = _cosine_states(delta_state, honest_mean_delta)
            attack_info = (
                client_result.get("metadata", {}).get("attack_info", {})
                if isinstance(client_result, Mapping)
                else {}
            )

            row = {
                "exp_name": exp_name,
                "seed": seed,
                "round": int(round_idx),
                "client_id": int(cid),

                "selected_in_round": int(cid in selected_client_ids or cid in participating_client_ids),
                "is_attacker": int(is_attacker),
                "role": role,
                "attack_type": attack_type,
                "paper_phase": attack_info.get("paper_phase", None),

                # Raw Shapley: the main target of this experiment
                "raw_global_shapley": raw_sv,
                "abs_raw_global_shapley": abs(raw_sv),

                # Effective Shapley: after SVRFL free-rider zero-out logic
                "effective_shapley": eff_sv_float,
                "was_zeroed_by_svrfl": int(
                    eff_sv_float is not None and abs(raw_sv) > 1e-12 and abs(eff_sv_float) <= 1e-12
                ),

                # SVRFL detector-side values
                "cosine_distance": _safe_float(cosine_distances.get(cid, None), default=0.0),
                "svrfl_feature_d": _safe_float(feature_values.get(cid, None), default=0.0),
                "cluster_label": cluster_labels.get(cid, None),

                "suspected_by_svrfl": int(cid in suspected_free_riders),
                "final_kept_for_aggregation": int(cid in final_keep_client_ids),
                "final_dropped_before_aggregation": int(cid in final_drop_client_ids),
                "upload_l2_norm": upload_l2,
                "cosine_to_honest_mean_update": cosine_to_honest_mean,

                # Utility / reputation snapshots
                "utility_before": (
                    None if cid not in utility_before else _safe_float(utility_before[cid])
                ),
                "utility_after": (
                    None if cid not in utility_after else _safe_float(utility_after[cid])
                ),
                "aggregation_utility_score": (
                    None if cid not in aggregation_utility_scores else _safe_float(aggregation_utility_scores[cid])
                ),
                "reputation_before": (
                    None if cid not in reputation_before else _safe_float(reputation_before[cid])
                ),
                "reputation_after": (
                    None if cid not in reputation_after else _safe_float(reputation_after[cid])
                ),
            }

            rows.append(row)

    return rows


def _rank_auc(scores: List[float], labels: List[int]) -> Optional[float]:
    """
    Compute binary AUC using rank statistics.
    labels: 1 for positive / attacker, 0 for negative / benign.

    Returns None if only one class exists.
    """
    if len(scores) != len(labels) or len(scores) == 0:
        return None

    pos = [(s, y) for s, y in zip(scores, labels) if int(y) == 1]
    neg = [(s, y) for s, y in zip(scores, labels) if int(y) == 0]

    n_pos = len(pos)
    n_neg = len(neg)

    if n_pos == 0 or n_neg == 0:
        return None

    # Tie-aware ranks
    indexed = sorted(enumerate(scores), key=lambda x: x[1])
    ranks = [0.0] * len(scores)

    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1

        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            original_idx = indexed[k][0]
            ranks[original_idx] = avg_rank

        i = j + 1

    sum_ranks_pos = sum(ranks[i] for i, y in enumerate(labels) if int(y) == 1)

    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _average_precision(scores: List[float], labels: List[int]) -> Optional[float]:
    """Average precision, with attackers as the positive class."""
    if len(scores) != len(labels) or not scores:
        return None
    n_pos = sum(int(label) == 1 for label in labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranked = sorted(
        enumerate(zip(scores, labels)),
        key=lambda item: (-float(item[1][0]), item[0]),
    )
    true_positive = 0
    precision_sum = 0.0
    for rank, (_, (_, label)) in enumerate(ranked, start=1):
        if int(label) == 1:
            true_positive += 1
            precision_sum += true_positive / rank
    return float(precision_sum / n_pos)


def _classification_metrics(predictions: List[int], labels: List[int]) -> Dict[str, float]:
    tp = sum(p == 1 and y == 1 for p, y in zip(predictions, labels))
    fp = sum(p == 1 and y == 0 for p, y in zip(predictions, labels))
    fn = sum(p == 0 and y == 1 for p, y in zip(predictions, labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _best_threshold_f1(
    scores: List[float],
    labels: List[int],
) -> Dict[str, Any]:
    """
    Find best threshold for both directions:
        pred = score >= threshold
        pred = score <= threshold

    Returns best precision / recall / f1.
    """
    if len(scores) == 0 or len(scores) != len(labels):
        return {
            "best_f1": None,
            "best_precision": None,
            "best_recall": None,
            "best_threshold": None,
            "best_direction": None,
        }

    unique_scores = sorted(set(float(s) for s in scores))
    if len(unique_scores) == 0:
        return {
            "best_f1": None,
            "best_precision": None,
            "best_recall": None,
            "best_threshold": None,
            "best_direction": None,
        }

    candidates = unique_scores[:]
    best = {
        "best_f1": -1.0,
        "best_precision": 0.0,
        "best_recall": 0.0,
        "best_threshold": None,
        "best_direction": None,
    }

    for direction in ["ge", "le"]:
        for th in candidates:
            if direction == "ge":
                preds = [1 if s >= th else 0 for s in scores]
            else:
                preds = [1 if s <= th else 0 for s in scores]

            tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
            fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
            fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2.0 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            if f1 > best["best_f1"]:
                best = {
                    "best_f1": float(f1),
                    "best_precision": float(precision),
                    "best_recall": float(recall),
                    "best_threshold": float(th),
                    "best_direction": direction,
                }

    return best


def _mean(values: List[float]) -> float:
    vals = [float(v) for v in values if v is not None]
    if len(vals) == 0:
        return 0.0
    return float(sum(vals) / len(vals))


def _quantile(values: List[float], q: float) -> Optional[float]:
    vals = sorted(float(v) for v in values if v is not None)
    if len(vals) == 0:
        return None
    if len(vals) == 1:
        return vals[0]

    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))

    if lo == hi:
        return vals[lo]

    return float(vals[lo] * (hi - pos) + vals[hi] * (pos - lo))


def summarize_global_shapley_probe_rows(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Summarize separability of raw Shapley vs SVRFL feature.

    Key outputs:
        - AUC of raw_global_shapley
        - AUC of abs_raw_global_shapley
        - AUC of svrfl_feature_d
        - best threshold F1
        - overlap ratio per round
    """
    rows = list(rows)
    if len(rows) == 0:
        return {
            "num_rows": 0,
            "score_summaries": {},
            "round_overlap_summary": {},
        }

    score_cols = [
        "raw_global_shapley",
        "abs_raw_global_shapley",
        "cosine_distance",
        "svrfl_feature_d",
    ]

    score_summaries: Dict[str, Any] = {}

    labels = [int(r.get("is_attacker", 0)) for r in rows]

    for col in score_cols:
        scores = [_safe_float(r.get(col, 0.0)) for r in rows]
        auc = _rank_auc(scores, labels)
        pr_auc = _average_precision(scores, labels)
        inverse_pr_auc = _average_precision([-score for score in scores], labels)

        if auc is None:
            auc_best_direction = None
            auc_direction_invariant = None
        else:
            auc_best_direction = "higher_is_attacker" if auc >= 0.5 else "lower_is_attacker"
            auc_direction_invariant = max(float(auc), float(1.0 - auc))

        best_f1 = _best_threshold_f1(scores, labels)

        benign_scores = [
            _safe_float(r.get(col, 0.0))
            for r in rows if int(r.get("is_attacker", 0)) == 0
        ]
        attacker_scores = [
            _safe_float(r.get(col, 0.0))
            for r in rows if int(r.get("is_attacker", 0)) == 1
        ]

        score_summaries[col] = {
            "auc": auc,
            "auc_best_direction": auc_best_direction,
            "auc_direction_invariant": auc_direction_invariant,
            "pr_auc": pr_auc,
            "pr_auc_direction_invariant": (
                None
                if pr_auc is None or inverse_pr_auc is None
                else max(float(pr_auc), float(inverse_pr_auc))
            ),
            "best_threshold_f1": best_f1,
            "benign_mean": _mean(benign_scores),
            "attacker_mean": _mean(attacker_scores),
            "benign_min": min(benign_scores) if benign_scores else None,
            "benign_max": max(benign_scores) if benign_scores else None,
            "attacker_min": min(attacker_scores) if attacker_scores else None,
            "attacker_max": max(attacker_scores) if attacker_scores else None,
        }

    # Round-level overlap of attacker raw Shapley into benign range / IQR
    by_round: Dict[int, List[Mapping[str, Any]]] = {}
    for r in rows:
        by_round.setdefault(int(r.get("round", -1)), []).append(r)

    overlap_rows = []
    for round_idx, round_rows in sorted(by_round.items()):
        benign_sv = [
            _safe_float(r.get("raw_global_shapley", 0.0))
            for r in round_rows if int(r.get("is_attacker", 0)) == 0
        ]
        attacker_sv = [
            _safe_float(r.get("raw_global_shapley", 0.0))
            for r in round_rows if int(r.get("is_attacker", 0)) == 1
        ]

        if not benign_sv or not attacker_sv:
            continue

        b_min, b_max = min(benign_sv), max(benign_sv)
        b_q1 = _quantile(benign_sv, 0.25)
        b_q3 = _quantile(benign_sv, 0.75)

        in_range = sum(1 for x in attacker_sv if b_min <= x <= b_max)
        in_iqr = sum(
            1 for x in attacker_sv
            if b_q1 is not None and b_q3 is not None and b_q1 <= x <= b_q3
        )

        overlap_rows.append({
            "round": int(round_idx),
            "num_benign": int(len(benign_sv)),
            "num_attacker": int(len(attacker_sv)),
            "attacker_in_benign_range_ratio": float(in_range / len(attacker_sv)),
            "attacker_in_benign_iqr_ratio": float(in_iqr / len(attacker_sv)),
            "benign_sv_min": float(b_min),
            "benign_sv_max": float(b_max),
            "benign_sv_q1": b_q1,
            "benign_sv_q3": b_q3,
            "attacker_sv_mean": _mean(attacker_sv),
            "benign_sv_mean": _mean(benign_sv),
        })

    round_overlap_summary = {
        "num_rounds": int(len(overlap_rows)),
        "mean_attacker_in_benign_range_ratio": _mean([
            x["attacker_in_benign_range_ratio"] for x in overlap_rows
        ]),
        "mean_attacker_in_benign_iqr_ratio": _mean([
            x["attacker_in_benign_iqr_ratio"] for x in overlap_rows
        ]),
        "by_round": overlap_rows,
    }

    detector_metrics = _classification_metrics(
        [int(r.get("suspected_by_svrfl", 0)) for r in rows], labels
    )
    topk_rows: List[Dict[str, Any]] = []
    for round_idx, round_rows in sorted(by_round.items()):
        num_attackers = sum(int(r.get("is_attacker", 0)) for r in round_rows)
        if num_attackers <= 0:
            continue
        ranked = sorted(
            round_rows,
            key=lambda r: float(r.get("svrfl_feature_d", 0.0)),
            reverse=True,
        )
        detected = sum(
            int(r.get("is_attacker", 0)) for r in ranked[:num_attackers]
        )
        topk_rows.append({
            "round": int(round_idx),
            "k": int(num_attackers),
            "detected_attackers": int(detected),
            "top_k_detection_rate": float(detected / num_attackers),
        })

    return {
        "num_rows": int(len(rows)),
        "num_attacker_rows": int(sum(labels)),
        "num_benign_rows": int(len(labels) - sum(labels)),
        "score_summaries": score_summaries,
        "round_overlap_summary": round_overlap_summary,
        "detector_classification_metrics": detector_metrics,
        "top_k_summary": {
            "mean_top_k_detection_rate": _mean(
                [row["top_k_detection_rate"] for row in topk_rows]
            ),
            "by_round": topk_rows,
        },
    }
