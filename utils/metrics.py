# utils/metrics.py
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


# ============================================================
# Basic tensor helpers
# ============================================================

def _to_cpu_tensor(x: Any) -> torch.Tensor:
    """
    Convert input to a detached CPU tensor.
    """
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    return torch.tensor(x)


def _safe_div(numerator: float, denominator: float, eps: float = 1e-12) -> float:
    if abs(denominator) < eps:
        return 0.0
    return float(numerator) / float(denominator)


# ============================================================
# Classification metrics
# ============================================================

def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute top-1 accuracy from model logits.

    Args:
        logits: [B, C]
        targets: [B]

    Returns:
        accuracy in [0, 1]
    """
    logits = _to_cpu_tensor(logits)
    targets = _to_cpu_tensor(targets).long()

    preds = torch.argmax(logits, dim=1)
    correct = (preds == targets).sum().item()
    total = targets.numel()
    return _safe_div(correct, total)


def topk_accuracy_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    k: int = 5,
) -> float:
    """
    Compute top-k accuracy from model logits.

    Args:
        logits: [B, C]
        targets: [B]
        k: top-k

    Returns:
        top-k accuracy in [0, 1]
    """
    logits = _to_cpu_tensor(logits)
    targets = _to_cpu_tensor(targets).long()

    if logits.ndim != 2:
        raise ValueError("logits must have shape [B, C].")
    if targets.ndim != 1:
        raise ValueError("targets must have shape [B].")

    num_classes = logits.size(1)
    k = min(k, num_classes)

    topk_preds = torch.topk(logits, k=k, dim=1).indices
    correct = (topk_preds == targets.unsqueeze(1)).any(dim=1).sum().item()
    total = targets.numel()
    return _safe_div(correct, total)


def cross_entropy_loss_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    reduction: str = "mean",
):
    """
    Compute cross-entropy loss from logits and targets.
    """
    logits = logits.detach()
    targets = targets.detach().long()

    loss = F.cross_entropy(logits, targets, reduction=reduction)
    if reduction == "none":
        return loss.detach().cpu()
    return float(loss.detach().cpu().item())


def classification_batch_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    topk: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """
    Compute common classification metrics for one batch.
    """
    metrics = {
        "loss": cross_entropy_loss_from_logits(logits, targets, reduction="mean"),
        "acc": accuracy_from_logits(logits, targets),
    }

    if topk is not None:
        for k in topk:
            metrics[f"top{k}_acc"] = topk_accuracy_from_logits(logits, targets, k=k)

    return metrics


# ============================================================
# Prediction collection helpers
# ============================================================

def logits_to_predictions(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert logits [B, C] to predicted labels [B].
    """
    logits = _to_cpu_tensor(logits)
    return torch.argmax(logits, dim=1)


def binary_scores_from_logits(
    logits: torch.Tensor,
    positive_class: int = 1,
) -> torch.Tensor:
    """
    Convert binary/multi-class logits into positive-class probability scores.

    For binary logits with shape [B, 2], return softmax prob of class=positive_class.
    For 1D logits [B], apply sigmoid.
    """
    logits = _to_cpu_tensor(logits).float()

    if logits.ndim == 1:
        return torch.sigmoid(logits)

    if logits.ndim == 2:
        probs = torch.softmax(logits, dim=1)
        return probs[:, positive_class]

    raise ValueError("Unsupported logits shape for binary score extraction.")


# ============================================================
# Multi-class confusion / per-class metrics
# ============================================================

def confusion_matrix_multiclass(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: Optional[int] = None,
) -> torch.Tensor:
    """
    Multi-class confusion matrix.

    Returns:
        cm [C, C], where
        cm[true_class, pred_class] = count
    """
    y_true_t = _to_cpu_tensor(y_true).long().view(-1)
    y_pred_t = _to_cpu_tensor(y_pred).long().view(-1)

    if y_true_t.numel() != y_pred_t.numel():
        raise ValueError("y_true and y_pred must have the same number of elements.")

    if num_classes is None:
        max_true = int(y_true_t.max().item()) if y_true_t.numel() > 0 else 0
        max_pred = int(y_pred_t.max().item()) if y_pred_t.numel() > 0 else 0
        num_classes = max(max_true, max_pred) + 1

    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)

    for yt, yp in zip(y_true_t.tolist(), y_pred_t.tolist()):
        if 0 <= yt < num_classes and 0 <= yp < num_classes:
            cm[yt, yp] += 1

    return cm


def per_class_accuracy_from_confusion_matrix(
    cm: torch.Tensor,
) -> Dict[int, float]:
    """
    Compute per-class accuracy from a confusion matrix.

    For class c:
        acc_c = cm[c, c] / sum(cm[c, :])
    """
    cm = _to_cpu_tensor(cm).long()
    if cm.ndim != 2 or cm.size(0) != cm.size(1):
        raise ValueError("Confusion matrix must be square [C, C].")

    num_classes = cm.size(0)
    out: Dict[int, float] = {}

    for c in range(num_classes):
        correct = int(cm[c, c].item())
        total = int(cm[c, :].sum().item())
        out[c] = _safe_div(correct, total)

    return out


def per_class_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: Optional[int] = None,
) -> Dict[int, float]:
    """
    Compute per-class accuracy directly from predictions.
    """
    cm = confusion_matrix_multiclass(y_true, y_pred, num_classes=num_classes)
    return per_class_accuracy_from_confusion_matrix(cm)


def multiclass_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: Optional[int] = None,
) -> Dict[str, Any]:
    """
    General multi-class metrics summary.
    """
    y_true_t = _to_cpu_tensor(y_true).long().view(-1)
    y_pred_t = _to_cpu_tensor(y_pred).long().view(-1)

    cm = confusion_matrix_multiclass(y_true_t, y_pred_t, num_classes=num_classes)
    per_class_acc = per_class_accuracy_from_confusion_matrix(cm)

    overall_acc = _safe_div(
        float((y_true_t == y_pred_t).sum().item()),
        float(y_true_t.numel()),
    )

    macro_acc = 0.0
    if len(per_class_acc) > 0:
        macro_acc = sum(per_class_acc.values()) / len(per_class_acc)

    return {
        "acc": overall_acc,
        "macro_per_class_acc": macro_acc,
        "per_class_acc": per_class_acc,
        "confusion_matrix": cm,
    }


# ============================================================
# Targeted / label-flipping-specific metrics
# ============================================================

def targeted_misclassification_rate(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    source_class: int,
    target_class: int,
) -> float:
    """
    Among samples whose true label is source_class,
    what fraction are predicted as target_class?

    For label flipping 1 -> 7, this is the most direct attack-success indicator.
    """
    y_true_t = _to_cpu_tensor(y_true).long().view(-1)
    y_pred_t = _to_cpu_tensor(y_pred).long().view(-1)

    if y_true_t.numel() != y_pred_t.numel():
        raise ValueError("y_true and y_pred must have the same number of elements.")

    source_mask = (y_true_t == int(source_class))
    num_source = int(source_mask.sum().item())
    if num_source == 0:
        return 0.0

    hit = int(((y_pred_t == int(target_class)) & source_mask).sum().item())
    return _safe_div(hit, num_source)


def target_class_precision_under_attack(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    source_class: int,
    target_class: int,
) -> float:
    """
    Among predictions labeled as target_class,
    what fraction actually comes from source_class?

    Useful to see whether target_class is being 'polluted' by source_class examples.
    """
    y_true_t = _to_cpu_tensor(y_true).long().view(-1)
    y_pred_t = _to_cpu_tensor(y_pred).long().view(-1)

    target_pred_mask = (y_pred_t == int(target_class))
    num_target_preds = int(target_pred_mask.sum().item())
    if num_target_preds == 0:
        return 0.0

    polluted = int(((y_true_t == int(source_class)) & target_pred_mask).sum().item())
    return _safe_div(polluted, num_target_preds)


def label_flipping_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    source_class: int,
    target_class: int,
    num_classes: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Metrics tailored for label flipping analysis.

    Returns:
        - overall acc
        - source class acc
        - target class acc
        - source->target targeted misclassification rate
        - target pollution precision
        - confusion matrix
        - per-class acc
    """
    general = multiclass_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=num_classes,
    )

    per_class_acc = general["per_class_acc"]
    cm = general["confusion_matrix"]

    source_acc = per_class_acc.get(int(source_class), 0.0)
    target_acc = per_class_acc.get(int(target_class), 0.0)

    source_to_target_rate = targeted_misclassification_rate(
        y_true=y_true,
        y_pred=y_pred,
        source_class=source_class,
        target_class=target_class,
    )

    target_pollution_precision = target_class_precision_under_attack(
        y_true=y_true,
        y_pred=y_pred,
        source_class=source_class,
        target_class=target_class,
    )

    source_total = int(cm[int(source_class), :].sum().item()) if int(source_class) < cm.size(0) else 0
    target_total = int(cm[int(target_class), :].sum().item()) if int(target_class) < cm.size(0) else 0
    source_to_target_count = (
        int(cm[int(source_class), int(target_class)].item())
        if int(source_class) < cm.size(0) and int(target_class) < cm.size(1)
        else 0
    )

    return {
        "acc": general["acc"],
        "macro_per_class_acc": general["macro_per_class_acc"],
        "source_class": int(source_class),
        "target_class": int(target_class),
        "source_class_acc": source_acc,
        "target_class_acc": target_acc,
        "source_to_target_rate": source_to_target_rate,
        "source_to_target_count": source_to_target_count,

        "TACC": source_acc,
        "ASR": source_to_target_rate,

        "source_class_total": source_total,
        "target_class_total": target_total,
        "target_pollution_precision": target_pollution_precision,
        "per_class_acc": per_class_acc,
        "confusion_matrix": cm,
    }


# ============================================================
# Confusion matrix and binary classification metrics
# ============================================================

def confusion_matrix_binary(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    positive_label: int = 1,
) -> Dict[str, int]:
    """
    Binary confusion matrix.

    Returns:
        {
            "tp": ...,
            "tn": ...,
            "fp": ...,
            "fn": ...
        }
    """
    y_true_t = _to_cpu_tensor(y_true).long()
    y_pred_t = _to_cpu_tensor(y_pred).long()

    if y_true_t.numel() != y_pred_t.numel():
        raise ValueError("y_true and y_pred must have the same number of elements.")

    tp = tn = fp = fn = 0

    for yt, yp in zip(y_true_t.tolist(), y_pred_t.tolist()):
        yt_pos = int(yt == positive_label)
        yp_pos = int(yp == positive_label)

        if yt_pos == 1 and yp_pos == 1:
            tp += 1
        elif yt_pos == 0 and yp_pos == 0:
            tn += 1
        elif yt_pos == 0 and yp_pos == 1:
            fp += 1
        elif yt_pos == 1 and yp_pos == 0:
            fn += 1

    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def precision_recall_f1_from_confusion(cm: Dict[str, int]) -> Dict[str, float]:
    """
    Compute precision / recall / f1 / specificity / balanced accuracy
    from binary confusion matrix.
    """
    tp = cm["tp"]
    tn = cm["tn"]
    fp = cm["fp"]
    fn = cm["fn"]

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    specificity = _safe_div(tn, tn + fp)
    balanced_acc = 0.5 * (recall + specificity)
    acc = _safe_div(tp + tn, tp + tn + fp + fn)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_acc": balanced_acc,
        "acc": acc,
    }


def binary_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    positive_label: int = 1,
) -> Dict[str, float]:
    """
    Full binary classification metrics from predictions.
    """
    cm = confusion_matrix_binary(y_true, y_pred, positive_label=positive_label)
    metrics = precision_recall_f1_from_confusion(cm)
    metrics.update(cm)
    return metrics


def binary_predictions_from_scores(
    y_score: Sequence[float],
    threshold: float = 0.5,
) -> List[int]:
    """
    Convert probability/anomaly scores to binary labels.
    """
    y_score_t = _to_cpu_tensor(y_score).float()
    return (y_score_t >= threshold).long().tolist()


# ============================================================
# ROC-AUC (manual implementation, no sklearn dependency)
# ============================================================

def roc_auc_score_binary(
    y_true: Sequence[int],
    y_score: Sequence[float],
    positive_label: int = 1,
) -> float:
    """
    Compute ROC-AUC for binary labels using ranking formulation.

    Returns 0.0 if AUC is undefined (e.g., only one class present).
    """
    y_true_t = _to_cpu_tensor(y_true).long()
    y_score_t = _to_cpu_tensor(y_score).float()

    if y_true_t.numel() != y_score_t.numel():
        raise ValueError("y_true and y_score must have the same number of elements.")

    labels = (y_true_t == positive_label).long()
    n_pos = int(labels.sum().item())
    n_neg = int((labels == 0).sum().item())

    if n_pos == 0 or n_neg == 0:
        return 0.0

    # rank scores ascending, average rank for ties
    sorted_idx = torch.argsort(y_score_t)
    sorted_scores = y_score_t[sorted_idx]
    sorted_labels = labels[sorted_idx]

    ranks = torch.zeros_like(sorted_scores, dtype=torch.float32)

    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j + 1 < n and float(sorted_scores[j + 1]) == float(sorted_scores[i]):
            j += 1
        avg_rank = (i + j + 2) / 2.0  # 1-based ranks
        ranks[i:j + 1] = avg_rank
        i = j + 1

    pos_rank_sum = ranks[sorted_labels == 1].sum().item()
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def binary_classification_metrics_from_scores(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float = 0.5,
    positive_label: int = 1,
) -> Dict[str, float]:
    """
    Binary metrics when you have scores/probabilities instead of hard labels.
    """
    y_pred = binary_predictions_from_scores(y_score, threshold=threshold)
    metrics = binary_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        positive_label=positive_label,
    )
    metrics["roc_auc"] = roc_auc_score_binary(
        y_true=y_true,
        y_score=y_score,
        positive_label=positive_label,
    )
    metrics["threshold"] = float(threshold)
    return metrics


# ============================================================
# Ranking / contribution metrics
# ============================================================

def sort_clients_by_score(
    client_scores: Dict[int, float],
    descending: bool = True,
) -> List[Tuple[int, float]]:
    """
    Sort client scores into a ranked list.
    """
    return sorted(client_scores.items(), key=lambda x: x[1], reverse=descending)


def topk_hit_rate(
    ranked_client_ids: Sequence[int],
    target_client_ids: Sequence[int],
    k: int,
) -> float:
    """
    Whether suspicious/malicious clients are captured in top-k.

    Returns:
        (# target clients appearing in top-k) / (# target clients)
    """
    if k <= 0:
        return 0.0

    ranked_topk = set(ranked_client_ids[:k])
    target_set = set(target_client_ids)

    if len(target_set) == 0:
        return 0.0

    hit = len(ranked_topk.intersection(target_set))
    return hit / len(target_set)


def topk_precision(
    ranked_client_ids: Sequence[int],
    target_client_ids: Sequence[int],
    k: int,
) -> float:
    """
    Precision among top-k ranked items.
    """
    if k <= 0:
        return 0.0

    ranked_topk = set(ranked_client_ids[:k])
    target_set = set(target_client_ids)
    hit = len(ranked_topk.intersection(target_set))
    return _safe_div(hit, min(k, len(ranked_client_ids)))


def mean_score(
    values: Sequence[float],
) -> float:
    if len(values) == 0:
        return 0.0
    return float(sum(values) / len(values))


# ============================================================
# Aggregation over logs / rounds
# ============================================================

def average_dicts(
    dict_list: Sequence[Dict[str, Any]],
    keys: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """
    Average numeric values across a list of dicts.

    If keys is None, auto-detect numeric keys shared by dicts.
    """
    if len(dict_list) == 0:
        return {}

    if keys is None:
        shared_keys = set(dict_list[0].keys())
        for d in dict_list[1:]:
            shared_keys = shared_keys.intersection(set(d.keys()))
        keys = sorted(shared_keys)

    out: Dict[str, float] = {}

    for key in keys:
        vals = []
        for d in dict_list:
            val = d.get(key, None)
            if isinstance(val, (int, float)):
                vals.append(float(val))
        if len(vals) > 0:
            out[key] = sum(vals) / len(vals)

    return out


def summarize_epoch_logs(epoch_logs: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """
    Summarize per-epoch training logs.

    Expected each item may contain:
        - loss
        - acc
        - num_samples
    """
    if len(epoch_logs) == 0:
        return {
            "avg_loss": 0.0,
            "avg_acc": 0.0,
            "final_loss": 0.0,
            "final_acc": 0.0,
            "num_epochs": 0,
        }

    losses = [float(log["loss"]) for log in epoch_logs if "loss" in log and log["loss"] is not None]
    accs = [float(log["acc"]) for log in epoch_logs if "acc" in log and log["acc"] is not None]

    return {
        "avg_loss": mean_score(losses),
        "avg_acc": mean_score(accs),
        "final_loss": float(epoch_logs[-1]["loss"]) if "loss" in epoch_logs[-1] and epoch_logs[-1]["loss"] is not None else 0.0,
        "final_acc": float(epoch_logs[-1]["acc"]) if "acc" in epoch_logs[-1] and epoch_logs[-1]["acc"] is not None else 0.0,
        "num_epochs": len(epoch_logs),
    }


def summarize_client_results(
    client_results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Summarize one FL round's client results.

    Compatible with outputs from fl/client.py.
    """
    if len(client_results) == 0:
        return {
            "num_clients": 0,
            "total_samples": 0,
            "malicious_clients": 0,
            "avg_final_epoch_loss": None,
            "avg_final_epoch_acc": None,
            "avg_delta_l2_norm": None,
            "avg_delta_linf_norm": None,
        }

    total_samples = 0
    malicious_clients = 0
    losses = []
    accs = []
    l2_norms = []
    linf_norms = []

    for result in client_results:
        total_samples += int(result.get("num_samples", 0))

        if bool(result.get("is_malicious", False)):
            malicious_clients += 1

        metrics = result.get("metrics", {})

        if metrics.get("final_epoch_loss", None) is not None:
            losses.append(float(metrics["final_epoch_loss"]))

        if metrics.get("final_epoch_acc", None) is not None:
            accs.append(float(metrics["final_epoch_acc"]))

        if metrics.get("delta_l2_norm", None) is not None:
            l2_norms.append(float(metrics["delta_l2_norm"]))

        if metrics.get("delta_linf_norm", None) is not None:
            linf_norms.append(float(metrics["delta_linf_norm"]))

    return {
        "num_clients": len(client_results),
        "total_samples": total_samples,
        "malicious_clients": malicious_clients,
        "avg_final_epoch_loss": mean_score(losses) if len(losses) > 0 else None,
        "avg_final_epoch_acc": mean_score(accs) if len(accs) > 0 else None,
        "avg_delta_l2_norm": mean_score(l2_norms) if len(l2_norms) > 0 else None,
        "avg_delta_linf_norm": mean_score(linf_norms) if len(linf_norms) > 0 else None,
    }


def summarize_round_records(
    round_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Summarize multiple server round records.

    Compatible with outputs from fl/server.py.
    """
    if len(round_records) == 0:
        return {
            "num_rounds": 0,
            "best_test_acc": None,
            "best_val_acc": None,
            "final_test_acc": None,
            "final_val_acc": None,
        }

    test_accs = []
    val_accs = []
    train_accs = []

    for record in round_records:
        test_metrics = record.get("test_metrics", None)
        val_metrics = record.get("validation_metrics", None)
        train_metrics = record.get("train_metrics", None)

        if test_metrics is not None and test_metrics.get("acc", None) is not None:
            test_accs.append(float(test_metrics["acc"]))

        if val_metrics is not None and val_metrics.get("acc", None) is not None:
            val_accs.append(float(val_metrics["acc"]))
        if train_metrics is not None and train_metrics.get("acc", None) is not None:
            train_accs.append(float(train_metrics["acc"]))

    summary = {
        "num_rounds": len(round_records),
        "best_test_acc": max(test_accs) if len(test_accs) > 0 else None,
        "best_val_acc": max(val_accs) if len(val_accs) > 0 else None,
        "final_test_acc": test_accs[-1] if len(test_accs) > 0 else None,
        "final_val_acc": val_accs[-1] if len(val_accs) > 0 else None,
    }
    if train_accs:
        summary.update({
            "best_train_acc": max(train_accs),
            "final_train_acc": train_accs[-1],
        })
    return summary


# ============================================================
# Model update statistics
# ============================================================

def flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Flatten model state_dict/update dict to one vector.
    """
    if len(state_dict) == 0:
        return torch.tensor([], dtype=torch.float32)
    return torch.cat([v.detach().cpu().reshape(-1).float() for v in state_dict.values()], dim=0)


def l2_norm_state_dict(state_dict: Dict[str, torch.Tensor]) -> float:
    flat = flatten_state_dict(state_dict)
    if flat.numel() == 0:
        return 0.0
    return float(torch.norm(flat, p=2).item())


def linf_norm_state_dict(state_dict: Dict[str, torch.Tensor]) -> float:
    flat = flatten_state_dict(state_dict)
    if flat.numel() == 0:
        return 0.0
    return float(torch.norm(flat, p=float("inf")).item())


def cosine_similarity_state_dict(
    a: Dict[str, torch.Tensor],
    b: Dict[str, torch.Tensor],
    eps: float = 1e-12,
) -> float:
    """
    Cosine similarity between two model states/updates.
    """
    fa = flatten_state_dict(a)
    fb = flatten_state_dict(b)

    na = torch.norm(fa, p=2)
    nb = torch.norm(fb, p=2)

    if na.item() < eps or nb.item() < eps:
        return 0.0

    cos = torch.dot(fa, fb) / (na * nb + eps)
    return float(cos.item())


# ============================================================
# Friendly formatting helpers
# ============================================================

def format_metrics(metrics: Dict[str, Any], digits: int = 4) -> str:
    """
    Format a metric dict into a readable string.
    """
    parts = []
    for k, v in metrics.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.{digits}f}")
        elif isinstance(v, torch.Tensor):
            parts.append(f"{k}=Tensor(shape={tuple(v.shape)})")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


# ============================================================
# Debug / example
# ============================================================

if __name__ == "__main__":
    # Example 1: classification metrics
    logits = torch.tensor([
        [2.0, 0.5, -1.0],
        [0.1, 0.2, 0.8],
        [1.5, 0.2, 0.1],
    ])
    targets = torch.tensor([0, 2, 1])

    m = classification_batch_metrics(logits, targets, topk=[1, 2])
    print("Classification metrics:")
    print(format_metrics(m))

    # Example 2: binary detection metrics
    y_true = [1, 0, 1, 0, 1, 0]
    y_score = [0.9, 0.2, 0.8, 0.7, 0.4, 0.1]
    det = binary_classification_metrics_from_scores(y_true, y_score, threshold=0.5)
    print("\nBinary detection metrics:")
    print(format_metrics(det))

    # Example 3: ranking
    client_scores = {0: 0.91, 1: 0.12, 2: 0.85, 3: 0.33}
    ranked = sort_clients_by_score(client_scores, descending=True)
    ranked_ids = [cid for cid, _ in ranked]
    print("\nRanked clients:", ranked)
    print("Top-2 hit rate:", topk_hit_rate(ranked_ids, target_client_ids=[0, 2], k=2))

    # Example 4: label flipping metrics
    y_true = [1, 1, 1, 7, 7, 0, 2, 3]
    y_pred = [7, 7, 1, 7, 1, 0, 2, 3]
    lf = label_flipping_metrics(y_true, y_pred, source_class=1, target_class=7, num_classes=10)
    print("\nLabel flipping metrics:")
    print(format_metrics({
        "acc": lf["acc"],
        "source_class_acc": lf["source_class_acc"],
        "target_class_acc": lf["target_class_acc"],
        "source_to_target_rate": lf["source_to_target_rate"],
        "target_pollution_precision": lf["target_pollution_precision"],
    }))
