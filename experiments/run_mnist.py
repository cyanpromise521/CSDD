# experiments/run_mnist.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
import hashlib
import importlib
import math
import os
import random
import sys
import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from openpyxl import load_workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

# ------------------------------------------------------------
# Make sure project root is importable when running as script
# ------------------------------------------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.mnist_loader import build_mnist_federated_data
from fl.client import build_client
from fl.server import build_server
from models.cnn_mnist import CNNMnist
from utils.logger import create_experiment_logger
from utils.metrics import (
    summarize_round_records,
    multiclass_classification_metrics,
)

from svrfl.shapley_estimator import (
    compute_classwise_direct_contributions,
    estimate_classwise_shapley_values,
    summarize_client_classwise_contributions,
)

from utils.global_shapley_probe import (
    build_global_shapley_probe_rows,
    summarize_global_shapley_probe_rows,
)


# ============================================================
# Default config
# ============================================================

def get_default_config() -> Dict[str, Any]:
    """Base configuration shared by the MNIST CSDD experiments."""
    return {
        # experiment identity
        "exp_name": "mnist_fedavg",
        "run_root": "./runs",

        # device
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "seed": 42,

        # dataset
        "data_dir": "./data",
        "n_clients": 20,
        "partition_type": "grouped",
        "non_iid_p": 0.5,
        "dirichlet_alpha": 0.5,
        "dirichlet_min_samples": 100,
        "dirichlet_max_retries": 100,
        "validation_size": 100,
        "root_size": 1000,
        "client_batch_size": 32,
        "global_batch_size": 128,
        "num_workers": 0,
        "pin_memory": False,
        "normalize": True,

        # malicious clients / attacks
        "malicious_client_ids": [],
        "client_type": "standard",  # default benign client type
        "attack_enabled": False,
        "attack_type": None,
        "attack_start_round": 1,
        "attack_params": {},

        # model / optimization
        "optimizer_name": "sgd",
        "lr": 0.001,
        "momentum": 0.3,
        "weight_decay": 0.0,

        # old mode
        "local_epochs": 1,
        # new paper-aligned mode:
        # if not None, benign clients train fixed number of steps per round
        "local_steps": None,

        "max_grad_norm": None,

        # federated training
        "num_rounds": 5,
        "client_fraction": 0.5,
        "aggregation_strategy": "fedavg_delta",
        "early_stopping_enabled": False,
        "early_stopping_metric": "val_acc",
        "early_stopping_min_rounds": 20,
        "early_stopping_patience": 10,
        "early_stopping_min_delta": 0.002,
        "evaluate_global_train_each_round": False,

        # robust aggregation options
        "trim_ratio": 0.1,
        "num_malicious_for_krum": 0,
        "num_selected_for_multikrum": None,

        # FLTrust root update options
        "root_optimizer_name": "sgd",
        "root_lr": 0.01,
        "root_momentum": 0.9,
        "root_weight_decay": 0.0,
        "root_local_epochs": 1,
        "root_local_steps": None,
        "root_max_grad_norm": None,

        # ----------------------------------------------------
        # SVRFL config
        # ----------------------------------------------------
        "svrfl_enabled": False,
        "svrfl_score_only": False,

        # shapley
        "svrfl_shapley_method": "mc",           # "mc" / "exact"
        "svrfl_shapley_num_mc": 30,
        "svrfl_shapley_seed_offset": 0,
        "svrfl_use_sample_weight": True,
        "svrfl_shapley_max_val_batches": None,

        # detector
        "svrfl_detector_enabled": True,
        "svrfl_detector_h": 200.0,
        "svrfl_detector_eps": 1e-12,
        "svrfl_detector_distance_power": 2.0,
        "svrfl_detector_abs_shapley": True,
        "svrfl_detector_kmeans_max_iter": 100,
        "svrfl_detector_kmeans_tol": 1e-8,

        # utility / reputation
        "svrfl_utility_alpha": 0.3,
        "svrfl_utility_init": 0.0,
        "svrfl_reputation_init": 0.0,
        "svrfl_zero_out_detected_free_riders": True,
        "svrfl_strict_positive_utility": True,
        "svrfl_fallback_keep_all_if_empty": True,

        # reputation update
        "svrfl_apply_free_rider_penalty": True,
        "svrfl_free_rider_penalty_value": 1.0,
        "svrfl_accepted_reward": 1.0,
        "svrfl_rejected_penalty": 0.0,
        "svrfl_update_reputation_after_selection": True,

        # aggregation decision
        "svrfl_drop_detected_free_riders_from_aggregation": True,

        # active pool by reputation
        "svrfl_use_reputation_active_pool": False,
        "svrfl_strict_negative_reputation": True,

        # debug / logging
        "svrfl_return_shapley_debug": True,

        # ----------------------------------------------------
        # Global Shapley separability probe
        # ----------------------------------------------------
        # This probe only exports SVRFL's already-computed raw global
        # Shapley values and detector-side features for offline analysis.
        # It does not change training, detection, utility, reputation,
        # or aggregation logic. It requires svrfl_enabled=True.
        "global_shapley_probe_enabled": False,
        "global_shapley_probe_save_csv": True,
        "global_shapley_probe_csv_name": "global_shapley_probe_records.csv",
        "global_shapley_probe_save_json": True,
        "global_shapley_probe_summary_name": "global_shapley_probe_summary.json",

        # ----------------------------------------------------
        # Class contribution analysis
        # ----------------------------------------------------
        "class_contribution_analysis_enabled": False,

        # choose branch: "direct" or "shapley"
        "class_contribution_mode": "direct",

        # shared validation settings
        "class_contribution_use_balanced_validation": False,
        "class_contribution_samples_per_class": 50,
        "class_contribution_max_val_batches": None,

        # direct branch settings
        "class_contribution_metric": "loss_reduction",   # "loss_reduction" / "acc_gain"

        # shapley branch settings
        "class_contribution_shapley_method": "mc",       # "mc" / "exact"
        "class_contribution_num_mc": 20,
        "class_contribution_use_sample_weight": False,

        # output settings
        "class_contribution_save_csv": True,
        "class_contribution_csv_name": "class_contribution_records.csv",
        "class_contribution_save_wide_csv": True,
        "class_contribution_save_long_csv": True,
        "class_contribution_wide_csv_name": "class_contribution_wide.csv",
        "class_contribution_long_csv_name": "class_contribution_long.csv",

        # readable xlsx workbook
        "class_contribution_save_xlsx": True,
        "class_contribution_xlsx_name": "class_contribution_views.xlsx",

        # logging
        "save_client_results_each_round": False,
        # Keep client results in memory when analysis needs them, while allowing
        # expensive full-update JSON serialization to be disabled separately.
        "save_client_results_json_each_round": True,
        "save_client_results_in_round_jsonl": True,
        "retain_client_results_after_analysis": True,
        "verbose": True,
    }


# ============================================================
# Utilities
# ============================================================

def set_random_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_int_sequence(values: Any) -> str:
    array = np.asarray([int(value) for value in values], dtype=np.int64)
    return hashlib.sha256(array.tobytes()).hexdigest()


def sha256_state_dict(state: Dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key, value in state.items():
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def is_free_rider_attack(attack_type: Optional[str]) -> bool:
    """Return whether this MNIST free-rider condition is supported."""
    if attack_type is None:
        return False
    return attack_type.lower() in {"dfr", "sdfr", "afr", "tffr_afr"}


def resolve_client_type_for_client(
    config: Dict[str, Any],
    client_id: int,
) -> str:
    """
    Decide which client shell to instantiate for this client.

    Rules:
        - benign -> config["client_type"] (usually "standard")
        - malicious TFFR-AFR -> train locally and upload an AFR update
        - malicious DFR/SDFR/AFR -> "free_rider"
        - otherwise -> "standard"
    """
    malicious_ids = set(config.get("malicious_client_ids", []))
    attack_type = config.get("attack_type", None)

    if client_id not in malicious_ids:
        return config.get("client_type", "standard")

    if attack_type and attack_type.lower() == "tffr_afr":
        return "tffr_afr"

    if is_free_rider_attack(attack_type):
        return "free_rider"

    return "standard"


def build_mnist_clients(
    config: Dict[str, Any],
    client_loaders: Dict[int, torch.utils.data.DataLoader],
    device: torch.device,
) -> List:
    """
    Build all FL clients for MNIST.
    """
    malicious_ids = set(config.get("malicious_client_ids", []))
    attack_type = config.get("attack_type", None)

    clients = []
    for client_id, train_loader in client_loaders.items():
        is_malicious = client_id in malicious_ids

        local_model = CNNMnist()
        client_type = resolve_client_type_for_client(config, client_id)

        attack_name = None
        if is_malicious:
            attack_name = attack_type if attack_type is not None else "malicious"

        client = build_client(
            client_id=client_id,
            model=local_model,
            train_loader=train_loader,
            device=device,
            criterion=nn.CrossEntropyLoss(),
            optimizer_name=config["optimizer_name"],
            lr=config["lr"],
            momentum=config["momentum"],
            weight_decay=config["weight_decay"],
            local_epochs=config["local_epochs"],
            local_steps=config.get("local_steps", None),
            max_grad_norm=config["max_grad_norm"],
            is_malicious=is_malicious,
            attack_name=attack_name,
            metadata={
                "dataset": "mnist",
                "client_type": client_type,
                "attack_params": copy.deepcopy(config.get("attack_params", {})),
                "attack_enabled": config.get("attack_enabled", False),
                "attack_start_round": config.get("attack_start_round", 1),
            },
            client_type=client_type,
        )
        clients.append(client)

    clients.sort(key=lambda c: c.client_id)
    return clients


def build_aggregation_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build aggregation kwargs based on selected strategy.
    """
    strategy = config["aggregation_strategy"].lower()
    kwargs: Dict[str, Any] = {}

    if strategy == "trimmed_mean":
        kwargs["trim_ratio"] = config["trim_ratio"]

    elif strategy == "multikrum_mean":
        kwargs["num_malicious"] = config["num_malicious_for_krum"]
        kwargs["num_selected"] = config["num_selected_for_multikrum"]

    return kwargs


def build_root_update_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build FLTrust root update kwargs.
    """
    return {
        "optimizer_name": config["root_optimizer_name"],
        "lr": config["root_lr"],
        "momentum": config["root_momentum"],
        "weight_decay": config["root_weight_decay"],
        "local_epochs": config["root_local_epochs"],
        "local_steps": config.get("root_local_steps", None),
        "max_grad_norm": config["root_max_grad_norm"],
    }


def build_attack_config(config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Build the server configuration for the selected free-rider condition."""
    attack_enabled = bool(config.get("attack_enabled", False))
    attack_type = config.get("attack_type", None)

    if not attack_enabled or attack_type is None:
        return None

    attack_type = attack_type.lower()

    return {
        "enabled": True,
        "type": attack_type,
        "params": copy.deepcopy(config.get("attack_params", {})),
        "attack_start_round": int(config.get("attack_start_round", 1)),
    }


def build_svrfl_config(config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Build SVRFL config passed into server.train_one_round().
    """
    if not bool(config.get("svrfl_enabled", False)):
        return None

    return {
        "enabled": True,
        "score_only": bool(config.get("svrfl_score_only", False)),

        # shapley
        "shapley_method": config["svrfl_shapley_method"],
        "shapley_num_mc": int(config["svrfl_shapley_num_mc"]),
        "shapley_seed_offset": int(config["svrfl_shapley_seed_offset"]),
        "use_sample_weight": bool(config["svrfl_use_sample_weight"]),
        "shapley_max_val_batches": config["svrfl_shapley_max_val_batches"],

        # detector
        "detector_enabled": bool(config.get("svrfl_detector_enabled", True)),
        "detector_h": float(config["svrfl_detector_h"]),
        "detector_eps": float(config["svrfl_detector_eps"]),
        "detector_distance_power": float(config["svrfl_detector_distance_power"]),
        "detector_abs_shapley": bool(config["svrfl_detector_abs_shapley"]),
        "detector_kmeans_max_iter": int(config["svrfl_detector_kmeans_max_iter"]),
        "detector_kmeans_tol": float(config["svrfl_detector_kmeans_tol"]),

        # utility / reputation
        "utility_alpha": float(config["svrfl_utility_alpha"]),
        "utility_init": float(config["svrfl_utility_init"]),
        "reputation_init": float(config["svrfl_reputation_init"]),
        "zero_out_detected_free_riders": bool(config["svrfl_zero_out_detected_free_riders"]),
        "strict_positive_utility": bool(config["svrfl_strict_positive_utility"]),
        "fallback_keep_all_if_empty": bool(config["svrfl_fallback_keep_all_if_empty"]),

        # reputation update
        "apply_free_rider_penalty": bool(config["svrfl_apply_free_rider_penalty"]),
        "free_rider_penalty_value": float(config["svrfl_free_rider_penalty_value"]),
        "accepted_reward": float(config["svrfl_accepted_reward"]),
        "rejected_penalty": float(config["svrfl_rejected_penalty"]),
        "update_reputation_after_selection": bool(config["svrfl_update_reputation_after_selection"]),

        # aggregation decision
        "drop_detected_free_riders_from_aggregation": bool(
            config["svrfl_drop_detected_free_riders_from_aggregation"]
        ),

        # active pool by reputation
        "use_reputation_active_pool": bool(config["svrfl_use_reputation_active_pool"]),
        "strict_negative_reputation": bool(config["svrfl_strict_negative_reputation"]),

        # debug
        "return_shapley_debug": bool(config["svrfl_return_shapley_debug"]),
    }


def validate_config(config: Dict[str, Any]) -> None:
    """
    Lightweight sanity checks before running experiment.
    """
    n_clients = int(config["n_clients"])
    malicious_ids = list(config.get("malicious_client_ids", []))
    attack_enabled = bool(config.get("attack_enabled", False))
    attack_type = config.get("attack_type", None)

    for cid in malicious_ids:
        if not (0 <= int(cid) < n_clients):
            raise ValueError(f"Invalid malicious client id: {cid}, n_clients={n_clients}")

    if attack_enabled and attack_type is None:
        raise ValueError("attack_enabled=True but attack_type is None.")

    if attack_type is not None and not is_free_rider_attack(attack_type):
        raise ValueError(f"Unsupported MNIST free-rider condition: {attack_type!r}")

    if config["aggregation_strategy"].lower() == "multikrum_mean":
        if config["num_malicious_for_krum"] < 0:
            raise ValueError("num_malicious_for_krum must be >= 0.")

    if bool(config.get("svrfl_enabled", False)):
        if config.get("validation_size", 0) <= 0:
            raise ValueError("SVRFL requires validation_size > 0.")
        if config["svrfl_shapley_method"] not in {"mc", "exact"}:
            raise ValueError("svrfl_shapley_method must be 'mc' or 'exact'.")
        if int(config["svrfl_shapley_num_mc"]) <= 0 and config["svrfl_shapley_method"] == "mc":
            raise ValueError("svrfl_shapley_num_mc must be positive when shapley_method='mc'.")

    if bool(config.get("global_shapley_probe_enabled", False)):
        if not bool(config.get("svrfl_enabled", False)):
            raise ValueError(
                "global_shapley_probe_enabled=True requires svrfl_enabled=True, "
                "because the probe reuses SVRFL raw global Shapley values."
            )

    if config.get("local_steps", None) is not None:
        if int(config["local_steps"]) <= 0:
            raise ValueError("local_steps must be positive when provided.")

    if config.get("root_local_steps", None) is not None:
        if int(config["root_local_steps"]) <= 0:
            raise ValueError("root_local_steps must be positive when provided.")


@torch.no_grad()
def collect_predictions_on_loader(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Collect y_true / y_pred on a dataloader for final evaluation analysis.
    """
    model.eval()

    all_y_true = []
    all_y_pred = []

    for batch in data_loader:
        if len(batch) < 2:
            raise ValueError("Each batch must contain at least (inputs, targets).")

        batch_x, batch_y = batch[0], batch[1]
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        logits = model(batch_x)
        preds = torch.argmax(logits, dim=1)

        all_y_true.append(batch_y.detach().cpu())
        all_y_pred.append(preds.detach().cpu())

    y_true = torch.cat(all_y_true, dim=0) if len(all_y_true) > 0 else torch.tensor([], dtype=torch.long)
    y_pred = torch.cat(all_y_pred, dim=0) if len(all_y_pred) > 0 else torch.tensor([], dtype=torch.long)

    return {
        "y_true": y_true,
        "y_pred": y_pred,
    }


def log_svrfl_round_summary(exp_logger: Any, round_record: Dict[str, Any]) -> None:
    """
    Lightweight SVRFL logging that does not require changing utils/logger.py.
    """
    svrfl_summary = round_record.get("svrfl_summary", None)
    if not svrfl_summary or not svrfl_summary.get("enabled", False):
        return

    detector_summary = svrfl_summary.get("detector_summary", {})
    utility_process_summary = svrfl_summary.get("utility_process_summary", {})
    shapley_summary = svrfl_summary.get("shapley_summary", {})

    if detector_summary.get("enabled", True):
        exp_logger.info(
            f"SVRFL | round={round_record['round_idx']} | "
            f"triggered={detector_summary.get('triggered', False)} | "
            f"num_fr={detector_summary.get('num_suspected_free_riders', 0)} | "
            f"fr_ids={detector_summary.get('suspected_free_riders', [])}"
        )
    else:
        exp_logger.info(
            f"SVRFL | round={round_record['round_idx']} | "
            "detector=disabled | scoring_only_for_auc=True"
        )

    exp_logger.info(
        f"SVRFL | round={round_record['round_idx']} | "
        f"shapley_mean={shapley_summary.get('mean', 0.0):.6f} | "
        f"shapley_min={shapley_summary.get('min', 0.0):.6f} | "
        f"shapley_max={shapley_summary.get('max', 0.0):.6f} | "
        f"shapley_sum={shapley_summary.get('sum', 0.0):.6f}"
    )

    exp_logger.info(
        f"SVRFL | round={round_record['round_idx']} | "
        f"kept={utility_process_summary.get('keep_client_ids', [])} | "
        f"dropped={utility_process_summary.get('drop_client_ids', [])}"
    )


# ============================================================
# Class contribution table helpers
# ============================================================

def _json_dumps_safe(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _extract_attack_info_from_client_result(client_result: Dict[str, Any]) -> Dict[str, Any]:
    metadata = client_result.get("metadata", {}) or {}
    attack_info = metadata.get("attack_info", {}) or {}
    return attack_info


def _extract_noise_scale_from_client_result(
    client_result: Dict[str, Any],
    round_record: Dict[str, Any],
) -> Optional[float]:
    """
    Try to retrieve noise_scale from attack_info or fallback to config.
    Works for both DFR-NS and AFR-NS.
    """
    attack_info = _extract_attack_info_from_client_result(client_result)

    if "noise_scale" in attack_info and attack_info["noise_scale"] is not None:
        return float(attack_info["noise_scale"])

    attack_summary = round_record.get("attack_summary", {}) or {}
    attack_params = attack_summary.get("attack_params", {}) or {}
    if "noise_scale" in attack_params and attack_params["noise_scale"] is not None:
        return float(attack_params["noise_scale"])

    return None


def _extract_attack_after_l2_from_client_result(
    client_result: Dict[str, Any],
) -> Optional[float]:
    attack_info = _extract_attack_info_from_client_result(client_result)
    if "after_l2" in attack_info and attack_info["after_l2"] is not None:
        return float(attack_info["after_l2"])

    metrics = client_result.get("metrics", {}) or {}
    if "attack_delta_l2_norm_after" in metrics and metrics["attack_delta_l2_norm_after"] is not None:
        return float(metrics["attack_delta_l2_norm_after"])

    if "delta_l2_norm" in metrics and metrics["delta_l2_norm"] is not None:
        return float(metrics["delta_l2_norm"])

    return None


def _extract_attack_after_linf_from_client_result(
    client_result: Dict[str, Any],
) -> Optional[float]:
    attack_info = _extract_attack_info_from_client_result(client_result)
    if "after_linf" in attack_info and attack_info["after_linf"] is not None:
        return float(attack_info["after_linf"])

    metrics = client_result.get("metrics", {}) or {}
    if "attack_delta_linf_norm_after" in metrics and metrics["attack_delta_linf_norm_after"] is not None:
        return float(metrics["attack_delta_linf_norm_after"])

    if "delta_linf_norm" in metrics and metrics["delta_linf_norm"] is not None:
        return float(metrics["delta_linf_norm"])

    return None


def _compute_top2_gap(class_score_dict: Dict[int, float]) -> float:
    vals = sorted([float(v) for v in class_score_dict.values()], reverse=True)
    if len(vals) == 0:
        return 0.0
    if len(vals) == 1:
        return float(vals[0])
    return float(vals[0] - vals[1])


def build_partition_audit_rows(
    client_metadata: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build compact, analysis-friendly rows describing a client partition."""
    rows: List[Dict[str, Any]] = []
    for client_id in sorted(client_metadata):
        metadata = client_metadata[client_id]
        label_hist = {
            int(k): int(v) for k, v in metadata.get("label_hist", {}).items()
        }
        num_samples = int(metadata.get("num_samples", sum(label_hist.values())))
        probabilities = [
            count / num_samples for count in label_hist.values()
            if num_samples > 0 and count > 0
        ]
        label_entropy = -sum(p * math.log(p) for p in probabilities)
        normalized_entropy = (
            label_entropy / math.log(10.0) if label_entropy > 0.0 else 0.0
        )
        dominant_class = max(label_hist, key=label_hist.get) if label_hist else -1
        dominant_count = label_hist.get(dominant_class, 0)

        row: Dict[str, Any] = {
            "client_id": int(client_id),
            "partition_type": metadata.get("partition_type"),
            "partition_seed": metadata.get("partition_seed"),
            "dirichlet_alpha": metadata.get("dirichlet_alpha"),
            "partition_attempts": metadata.get("partition_attempts"),
            "group_id": metadata.get("group_id"),
            "num_samples": num_samples,
            "dominant_class": int(dominant_class),
            "dominant_class_ratio": (
                float(dominant_count / num_samples) if num_samples > 0 else 0.0
            ),
            "label_entropy": float(label_entropy),
            "normalized_label_entropy": float(normalized_entropy),
        }
        for class_id in range(10):
            row[f"class_{class_id}_count"] = int(label_hist.get(class_id, 0))
        rows.append(row)
    return rows


def build_class_contribution_rows(
    round_idx: int,
    round_record: Dict[str, Any],
    classwise_scores: Dict[int, Dict[int, float]],
    classwise_summaries: Dict[int, Dict[str, Any]],
    seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Summary table rows: one row per (round, client),
    keeping compact summary fields + json-encoded vectors.
    """
    rows: List[Dict[str, Any]] = []

    client_results = round_record.get("client_results", [])
    client_result_map: Dict[int, Dict[str, Any]] = {}
    for r in client_results:
        cid = int(r["client_id"])
        client_result_map[cid] = r

    malicious_client_ids = set(int(x) for x in round_record.get("malicious_client_ids", []))

    for client_id in sorted(classwise_scores.keys()):
        class_score_dict = classwise_scores[client_id]
        summary = classwise_summaries[client_id]
        client_result = client_result_map.get(client_id, {})

        top2_gap = _compute_top2_gap(class_score_dict)
        noise_scale = _extract_noise_scale_from_client_result(client_result, round_record)
        attack_after_l2 = _extract_attack_after_l2_from_client_result(client_result)
        attack_after_linf = _extract_attack_after_linf_from_client_result(client_result)

        row = {
            "round": int(round_idx),
            "client_id": int(client_id),
            "seed": None if seed is None else int(seed),
            "is_attacker": int(
                client_id in malicious_client_ids or bool(client_result.get("is_malicious", False))
            ),
            "attack_type": client_result.get("attack_name", round_record.get("attack_type", None)),
            "noise_scale": noise_scale,
            "attack_after_l2": attack_after_l2,
            "attack_after_linf": attack_after_linf,
            "num_samples": int(client_result.get("num_samples", 0)),
            "main_class": int(summary["main_class"]),
            "max_score": round(float(summary["max_score"]), 6),
            "min_score": round(float(summary["min_score"]), 6),
            "top2_score_gap": round(float(top2_gap), 6),
            "sum_positive": round(float(summary["sum_positive"]), 6),
            "sum_negative": round(float(summary["sum_negative"]), 6),
            "positive_peak_ratio": round(float(summary["positive_peak_ratio"]), 6),
            "variance": round(float(summary["variance"]), 6),
            "num_positive_classes": int(summary["num_positive_classes"]),
            "class_vector_json": _json_dumps_safe(summary["vector"]),
            "class_score_dict_json": _json_dumps_safe(
                {int(k): float(v) for k, v in class_score_dict.items()}
            ),
        }
        rows.append(row)

    return rows


def build_class_contribution_wide_rows(
    round_idx: int,
    round_record: Dict[str, Any],
    classwise_scores: Dict[int, Dict[int, float]],
    classwise_summaries: Dict[int, Dict[str, Any]],
    seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Wide table rows: one row per (round, client), with class_0 ... class_9 expanded.
    """
    rows: List[Dict[str, Any]] = []

    client_results = round_record.get("client_results", [])
    client_result_map: Dict[int, Dict[str, Any]] = {}
    for r in client_results:
        client_result_map[int(r["client_id"])] = r

    malicious_client_ids = set(int(x) for x in round_record.get("malicious_client_ids", []))

    for client_id in sorted(classwise_scores.keys()):
        class_score_dict = classwise_scores[client_id]
        summary = classwise_summaries[client_id]
        client_result = client_result_map.get(client_id, {})

        top2_gap = _compute_top2_gap(class_score_dict)
        noise_scale = _extract_noise_scale_from_client_result(client_result, round_record)
        attack_after_l2 = _extract_attack_after_l2_from_client_result(client_result)
        attack_after_linf = _extract_attack_after_linf_from_client_result(client_result)

        row = {
            "round": int(round_idx),
            "client_id": int(client_id),
            "seed": None if seed is None else int(seed),
            "is_attacker": int(
                client_id in malicious_client_ids or bool(client_result.get("is_malicious", False))
            ),
            "attack_type": client_result.get("attack_name", round_record.get("attack_type", None)),
            "noise_scale": None if noise_scale is None else round(float(noise_scale), 6),
            "attack_after_l2": None if attack_after_l2 is None else round(float(attack_after_l2), 6),
            "attack_after_linf": None if attack_after_linf is None else round(float(attack_after_linf), 6),
            "num_samples": int(client_result.get("num_samples", 0)),
            "main_class": int(summary["main_class"]),
            "max_score": round(float(summary["max_score"]), 4),
            "min_score": round(float(summary["min_score"]), 4),
            "top2_score_gap": round(float(top2_gap), 4),
            "sum_positive": round(float(summary["sum_positive"]), 4),
            "sum_negative": round(float(summary["sum_negative"]), 4),
            "positive_peak_ratio": round(float(summary["positive_peak_ratio"]), 4),
            "variance": round(float(summary["variance"]), 4),
            "num_positive_classes": int(summary["num_positive_classes"]),
        }

        for class_id in sorted(class_score_dict.keys()):
            row[f"class_{int(class_id)}"] = round(float(class_score_dict[class_id]), 4)

        rows.append(row)

    return rows


def build_class_contribution_long_rows(
    round_idx: int,
    round_record: Dict[str, Any],
    classwise_scores: Dict[int, Dict[int, float]],
    seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Long table rows: one row per (round, client, class).
    """
    rows: List[Dict[str, Any]] = []

    client_results = round_record.get("client_results", [])
    client_result_map: Dict[int, Dict[str, Any]] = {}
    for r in client_results:
        client_result_map[int(r["client_id"])] = r

    malicious_client_ids = set(int(x) for x in round_record.get("malicious_client_ids", []))

    for client_id in sorted(classwise_scores.keys()):
        client_result = client_result_map.get(client_id, {})
        noise_scale = _extract_noise_scale_from_client_result(client_result, round_record)

        for class_id in sorted(classwise_scores[client_id].keys()):
            rows.append({
                "round": int(round_idx),
                "client_id": int(client_id),
                "seed": None if seed is None else int(seed),
                "is_attacker": int(
                    client_id in malicious_client_ids or bool(client_result.get("is_malicious", False))
                ),
                "attack_type": client_result.get("attack_name", round_record.get("attack_type", None)),
                "noise_scale": noise_scale,
                "num_samples": int(client_result.get("num_samples", 0)),
                "class_id": int(class_id),
                "contribution": round(float(classwise_scores[client_id][class_id]), 6),
            })

    return rows


def summarize_class_contribution_group_stats(
    rows: List[Dict[str, Any]]
) -> Dict[str, Dict[str, float]]:
    benign_rows = [r for r in rows if int(r["is_attacker"]) == 0]
    attacker_rows = [r for r in rows if int(r["is_attacker"]) == 1]

    def _mean(items: List[Dict[str, Any]], key: str) -> float:
        if not items:
            return 0.0
        values = [x[key] for x in items if x.get(key, None) is not None]
        if not values:
            return 0.0
        return float(sum(float(v) for v in values) / len(values))

    return {
        "benign": {
            "count": float(len(benign_rows)),
            "mean_sum_positive": _mean(benign_rows, "sum_positive"),
            "mean_peak_ratio": _mean(benign_rows, "positive_peak_ratio"),
            "mean_variance": _mean(benign_rows, "variance"),
            "mean_top2_score_gap": _mean(benign_rows, "top2_score_gap"),
        },
        "attacker": {
            "count": float(len(attacker_rows)),
            "mean_sum_positive": _mean(attacker_rows, "sum_positive"),
            "mean_peak_ratio": _mean(attacker_rows, "positive_peak_ratio"),
            "mean_variance": _mean(attacker_rows, "variance"),
            "mean_top2_score_gap": _mean(attacker_rows, "top2_score_gap"),
        },
    }


def log_class_contribution_round_summary(
    exp_logger: Any,
    round_idx: int,
    grouped_stats: Dict[str, Dict[str, float]],
    mode: str,
) -> None:
    exp_logger.info(
        f"ClassContribution | mode={mode} | round={round_idx} | "
        f"benign_count={grouped_stats['benign']['count']:.0f} | "
        f"attacker_count={grouped_stats['attacker']['count']:.0f} | "
        f"benign_sum_positive={grouped_stats['benign']['mean_sum_positive']:.6f} | "
        f"attacker_sum_positive={grouped_stats['attacker']['mean_sum_positive']:.6f} | "
        f"benign_peak={grouped_stats['benign']['mean_peak_ratio']:.6f} | "
        f"attacker_peak={grouped_stats['attacker']['mean_peak_ratio']:.6f} | "
        f"benign_var={grouped_stats['benign']['mean_variance']:.6f} | "
        f"attacker_var={grouped_stats['attacker']['mean_variance']:.6f} | "
        f"benign_top2_gap={grouped_stats['benign']['mean_top2_score_gap']:.6f} | "
        f"attacker_top2_gap={grouped_stats['attacker']['mean_top2_score_gap']:.6f}"
    )


def save_class_contribution_views_xlsx(
    exp_dir: str,
    wide_rows: List[Dict[str, Any]],
    stats_by_round: List[Dict[str, Any]],
    xlsx_name: str = "class_contribution_views.xlsx",
    round_digits: int = 3,
) -> Optional[str]:
    """
    Export readable class-contribution views to a multi-sheet Excel workbook.

    Sheets:
        - overview
        - all_clients
        - benign_only
        - attacker_only
        - group_mean_by_round
        - stats_by_round
        - round_001, round_002, ...
    """
    if len(wide_rows) == 0:
        return None

    output_path = os.path.join(exp_dir, xlsx_name)

    df_all = pd.DataFrame(wide_rows).copy()

    class_cols = sorted(
        [c for c in df_all.columns if c.startswith("class_")],
        key=lambda x: int(x.split("_")[1]),
    )

    preferred_prefix = [
        "round", "client_id", "seed", "is_attacker", "attack_type",
        "noise_scale", "attack_after_l2", "attack_after_linf",
        "num_samples", "main_class", "max_score", "min_score",
        "top2_score_gap", "sum_positive", "sum_negative",
        "positive_peak_ratio", "variance", "num_positive_classes",
    ]
    ordered_cols = [c for c in preferred_prefix if c in df_all.columns] + class_cols
    remaining_cols = [c for c in df_all.columns if c not in ordered_cols]
    df_all = df_all[ordered_cols + remaining_cols]

    float_cols = df_all.select_dtypes(include=["float"]).columns.tolist()
    if float_cols:
        df_all[float_cols] = df_all[float_cols].round(4)

    if "is_attacker" in df_all.columns:
        df_benign = df_all[df_all["is_attacker"] == 0].copy()
        df_attacker = df_all[df_all["is_attacker"] == 1].copy()
    else:
        df_benign = df_all.copy()
        df_attacker = df_all.iloc[0:0].copy()

    # group mean by round
    if "round" in df_all.columns and "is_attacker" in df_all.columns:
        mean_cols = [c for c in [
            "sum_positive", "sum_negative", "positive_peak_ratio",
            "variance", "num_positive_classes", "top2_score_gap",
            "attack_after_l2", "attack_after_linf"
        ] if c in df_all.columns] + class_cols

        grouped = (
            df_all.groupby(["round", "is_attacker"], as_index=False)[mean_cols]
            .mean()
            .sort_values(["round", "is_attacker"])
        )
        grouped["group"] = grouped["is_attacker"].map({0: "benign", 1: "attacker"})
        df_group_mean = grouped[["round", "group"] + mean_cols].copy()
        if mean_cols:
            df_group_mean[mean_cols] = df_group_mean[mean_cols].round(4)
    else:
        df_group_mean = pd.DataFrame()

    # flatten stats_by_round
    stats_rows = []
    for item in stats_by_round:
        round_idx = item.get("round", None)
        mode = item.get("class_contribution_mode", None)
        noise_scale = item.get("noise_scale", None)

        benign = item.get("benign", {}) or {}
        attacker = item.get("attacker", {}) or {}

        stats_rows.append({
            "round": round_idx,
            "mode": mode,
            "noise_scale": noise_scale,
            "benign_count": benign.get("count", 0.0),
            "benign_mean_sum_positive": benign.get("mean_sum_positive", 0.0),
            "benign_mean_peak_ratio": benign.get("mean_peak_ratio", 0.0),
            "benign_mean_variance": benign.get("mean_variance", 0.0),
            "benign_mean_top2_score_gap": benign.get("mean_top2_score_gap", 0.0),
            "attacker_count": attacker.get("count", 0.0),
            "attacker_mean_sum_positive": attacker.get("mean_sum_positive", 0.0),
            "attacker_mean_peak_ratio": attacker.get("mean_peak_ratio", 0.0),
            "attacker_mean_variance": attacker.get("mean_variance", 0.0),
            "attacker_mean_top2_score_gap": attacker.get("mean_top2_score_gap", 0.0),
        })

    df_stats = pd.DataFrame(stats_rows)
    if not df_stats.empty:
        float_cols_stats = df_stats.select_dtypes(include=["float"]).columns.tolist()
        if float_cols_stats:
            df_stats[float_cols_stats] = df_stats[float_cols_stats].round(4)

    df_overview = pd.DataFrame([{
        "item": "num_rows_all_clients",
        "value": int(len(df_all)),
    }, {
        "item": "num_rows_benign",
        "value": int(len(df_benign)),
    }, {
        "item": "num_rows_attacker",
        "value": int(len(df_attacker)),
    }, {
        "item": "num_rounds_in_table",
        "value": int(df_all["round"].nunique()) if "round" in df_all.columns else 0,
    }, {
        "item": "num_class_columns",
        "value": int(len(class_cols)),
    }])

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df_overview.to_excel(writer, sheet_name="overview", index=False)
        df_all.to_excel(writer, sheet_name="all_clients", index=False)
        df_benign.to_excel(writer, sheet_name="benign_only", index=False)
        df_attacker.to_excel(writer, sheet_name="attacker_only", index=False)

        if not df_group_mean.empty:
            df_group_mean.to_excel(writer, sheet_name="group_mean_by_round", index=False)

        if not df_stats.empty:
            df_stats.to_excel(writer, sheet_name="stats_by_round", index=False)

        if "round" in df_all.columns:
            round_values = sorted(df_all["round"].dropna().unique().tolist())
            for r in round_values:
                sheet_name = f"round_{int(r):0{round_digits}d}"
                df_round = df_all[df_all["round"] == r].copy()
                df_round.to_excel(writer, sheet_name=sheet_name, index=False)

    # format workbook
    wb = load_workbook(output_path)

    header_fill = PatternFill(fill_type="solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    center_align = Alignment(horizontal="center", vertical="center")

    for ws in wb.worksheets:
        ws.freeze_panes = "A2"

        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = center_align

        for col_idx, column_cells in enumerate(ws.columns, start=1):
            max_len = 0
            col_letter = get_column_letter(col_idx)
            for cell in column_cells:
                val = "" if cell.value is None else str(cell.value)
                if len(val) > max_len:
                    max_len = len(val)
            ws.column_dimensions[col_letter].width = min(max(max_len + 2, 10), 22)

        class_col_indices = []
        for idx, cell in enumerate(ws[1], start=1):
            if isinstance(cell.value, str) and cell.value.startswith("class_"):
                class_col_indices.append(idx)

        for idx in class_col_indices:
            col_letter = get_column_letter(idx)
            data_range = f"{col_letter}2:{col_letter}{ws.max_row}"
            ws.conditional_formatting.add(
                data_range,
                ColorScaleRule(
                    start_type="num", start_value=-0.5, start_color="F8696B",
                    mid_type="num", mid_value=0.0, mid_color="FFFFFF",
                    end_type="num", end_value=0.5, end_color="63BE7B",
                )
            )

    wb.save(output_path)
    return output_path


# ============================================================
# Main experiment pipeline
# ============================================================

def run_mnist_experiment(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Run a full MNIST federated learning experiment.

    Returns:
        {
            "config": ...,
            "bundle": ...,
            "server": ...,
            "history": ...,
            "summary": ...,
            "exp_dir": ...,
            "eval_analysis": ...,
            "class_contribution_xlsx_path": ...
        }
    """
    if config is None:
        config = get_default_config()
    else:
        merged = get_default_config()
        merged.update(config)
        config = merged

    validate_config(config)

    # Each experiment starts with a fresh client cache and broadcast history.
    if config.get("attack_enabled"):
        attack = config["attack_type"].lower()
        module = "afr" if attack == "tffr_afr" else attack
        importlib.import_module(f"attacks.{module}").reset_attackers()

    # If class contribution analysis is enabled, we must keep per-round client_results
    if bool(config.get("class_contribution_analysis_enabled", False)):
        config["save_client_results_each_round"] = True

    set_random_seed(config["seed"])
    device = torch.device(config["device"])

    exp_logger = create_experiment_logger(
        exp_name=config["exp_name"],
        root_dir=config["run_root"],
        with_timestamp=True,
        console=True,
    )
    exp_logger.log_section("MNIST Federated Learning Experiment")
    exp_logger.save_config(config)

    # --------------------------------------------------------
    # 1. Load federated MNIST data
    # --------------------------------------------------------
    exp_logger.info("Loading federated MNIST data...")

    bundle = build_mnist_federated_data(
        data_dir=config["data_dir"],
        n_clients=config["n_clients"],
        p=config["non_iid_p"],
        partition_type=config.get("partition_type", "grouped"),
        # IID/grouped runs record Dirichlet alpha as null.  The loader still
        # accepts a positive placeholder for its unused Dirichlet parameter.
        dirichlet_alpha=float(
            config.get("dirichlet_alpha", 0.5)
            if config.get("dirichlet_alpha", None) is not None
            else 0.5
        ),
        dirichlet_min_samples=int(config.get("dirichlet_min_samples", 100)),
        dirichlet_max_retries=int(config.get("dirichlet_max_retries", 100)),
        seed=config["seed"],
        normalize=config["normalize"],
        validation_size=config["validation_size"],
        root_size=config["root_size"],
        client_batch_size=config["client_batch_size"],
        global_batch_size=config["global_batch_size"],
        num_workers=config["num_workers"],
        pin_memory=config["pin_memory"],
        balanced_validation=bool(config.get("class_contribution_use_balanced_validation", False)),
        validation_samples_per_class=int(config.get("class_contribution_samples_per_class", 50)),
    )

    global_train_eval_loader = None
    if bool(config.get("evaluate_global_train_each_round", False)):
        global_train_eval_loader = torch.utils.data.DataLoader(
            bundle.train_dataset,
            batch_size=int(config["global_batch_size"]),
            shuffle=False,
            num_workers=int(config["num_workers"]),
            pin_memory=bool(config["pin_memory"]),
        )

    exp_logger.info(f"Number of clients: {len(bundle.client_loaders)}")
    exp_logger.info(f"Test size: {len(bundle.test_dataset)}")
    exp_logger.info(f"Validation size: {len(bundle.validation_dataset)}")
    exp_logger.info(f"Root size: {len(bundle.root_dataset)}")

    partition_audit_rows = build_partition_audit_rows(bundle.client_metadata)
    exp_logger.save_csv(partition_audit_rows, "client_label_distribution.csv")
    exp_logger.save_json(
        {
            "partition_type": config.get("partition_type", "grouped"),
            "non_iid_p": config.get("non_iid_p"),
            "dirichlet_alpha": config.get("dirichlet_alpha"),
            "dirichlet_min_samples": config.get("dirichlet_min_samples"),
            "dirichlet_max_retries": config.get("dirichlet_max_retries"),
            "clients": partition_audit_rows,
        },
        "partition_summary.json",
    )
    exp_logger.info(
        "Partition audit | "
        f"type={config.get('partition_type', 'grouped')} | "
        f"alpha={config.get('dirichlet_alpha', None)} | "
        f"min_client_samples={min(row['num_samples'] for row in partition_audit_rows)} | "
        f"max_client_samples={max(row['num_samples'] for row in partition_audit_rows)}"
    )

    if bool(config.get("class_contribution_analysis_enabled", False)):
        if getattr(bundle, "classwise_validation_loaders", None) is None:
            raise RuntimeError(
                "class_contribution_analysis_enabled=True, but "
                "bundle.classwise_validation_loaders is None. "
                "Please confirm mnist_loader.py has been updated."
            )

        exp_logger.info(
            f"Class contribution analysis enabled | "
            f"mode={config.get('class_contribution_mode', 'direct')} | "
            f"balanced_validation={config.get('class_contribution_use_balanced_validation', False)} | "
            f"samples_per_class={config.get('class_contribution_samples_per_class', 50)}"
        )

        for class_id in sorted(bundle.classwise_validation_loaders.keys()):
            exp_logger.info(
                f"Classwise validation | class={class_id} | "
                f"size={len(bundle.classwise_validation_loaders[class_id].dataset)}"
            )

    exp_logger.info(f"Malicious client ids: {config.get('malicious_client_ids', [])}")
    exp_logger.info(f"Attack enabled: {config.get('attack_enabled', False)}")
    exp_logger.info(f"Attack type: {config.get('attack_type', None)}")
    exp_logger.info(f"SVRFL enabled: {config.get('svrfl_enabled', False)}")
    exp_logger.info(f"Local epochs: {config.get('local_epochs', None)}")
    exp_logger.info(f"Local steps: {config.get('local_steps', None)}")
    exp_logger.info(f"Client batch size: {config.get('client_batch_size', None)}")

    # --------------------------------------------------------
    # 2. Build clients
    # --------------------------------------------------------
    exp_logger.info("Building clients...")

    clients = build_mnist_clients(
        config=config,
        client_loaders=bundle.client_loaders,
        device=device,
    )

    exp_logger.info(f"Built {len(clients)} clients.")

    benign_count = sum(1 for c in clients if not c.is_malicious)
    malicious_count = sum(1 for c in clients if c.is_malicious)
    free_rider_count = sum(
        1 for c in clients
        if c.is_malicious and c.__class__.__name__.lower().startswith("freerider")
    )

    exp_logger.info(f"Benign clients: {benign_count}")
    exp_logger.info(f"Malicious clients: {malicious_count}")
    exp_logger.info(f"Free-rider shell clients: {free_rider_count}")

    # --------------------------------------------------------
    # 3. Build global model and server
    # --------------------------------------------------------
    exp_logger.info("Building global model and server...")

    global_model = CNNMnist()

    server = build_server(
        global_model=global_model,
        clients=clients,
        device=device,
        test_loader=bundle.test_loader,
        validation_loader=bundle.validation_loader,
        root_loader=bundle.root_loader,
        criterion=nn.CrossEntropyLoss(),
        client_fraction=config["client_fraction"],
        random_seed=config["seed"],
    )

    private_partition_hashes = {}
    for client_id, dataset in bundle.client_datasets.items():
        indices = getattr(dataset, "indices", None)
        if indices is None:
            raise TypeError("MNIST reproducibility audit requires Subset client datasets.")
        private_partition_hashes[str(client_id)] = {
            "num_samples": len(indices),
            "indices_sha256": sha256_int_sequence(indices),
        }
    initial_global_state = server.get_global_state()
    exp_logger.save_json(
        {
            "seed": int(config["seed"]),
            "partition_type": config["partition_type"],
            "dirichlet_alpha": config.get("dirichlet_alpha"),
            "client_fraction": float(config["client_fraction"]),
            "malicious_client_ids": list(config["malicious_client_ids"]),
            "initial_model_sha256": sha256_state_dict(initial_global_state),
            "private_partitions": private_partition_hashes,
        },
        "reproducibility_audit.json",
    )

    # --------------------------------------------------------
    # 4. Train
    # --------------------------------------------------------
    exp_logger.log_section("Training Start")

    aggregation_kwargs = build_aggregation_kwargs(config)
    root_update_kwargs = build_root_update_kwargs(config)
    attack_config = build_attack_config(config)
    svrfl_config = build_svrfl_config(config)

    if attack_config is not None:
        exp_logger.info(f"Server-side attack config: {attack_config}")
    else:
        exp_logger.info("Server-side attack config: None")

    if svrfl_config is not None:
        exp_logger.info(f"SVRFL config: {svrfl_config}")
    else:
        exp_logger.info("SVRFL config: None")

    round_records = []
    class_contribution_rows_all: List[Dict[str, Any]] = []
    class_contribution_wide_rows_all: List[Dict[str, Any]] = []
    class_contribution_long_rows_all: List[Dict[str, Any]] = []
    class_contribution_stats_by_round: List[Dict[str, Any]] = []

    global_shapley_probe_rows: List[Dict[str, Any]] = []
    global_shapley_probe_summary: Dict[str, Any] = {}

    early_stopping_enabled = bool(config.get("early_stopping_enabled", False))
    early_stopping_metric = str(config.get("early_stopping_metric", "val_acc"))
    early_stopping_min_rounds = int(config.get("early_stopping_min_rounds", 20))
    early_stopping_patience = int(config.get("early_stopping_patience", 10))
    early_stopping_min_delta = float(config.get("early_stopping_min_delta", 0.002))
    early_stopping_round_to_multiple = max(
        1, int(config.get("early_stopping_round_to_multiple", 1))
    )
    early_stopping_best_value = float("-inf")
    early_stopping_best_round = 0
    early_stopping_rounds_since_improvement = 0
    early_stopping_triggered = False
    early_stopping_detected_round = None
    early_stopping_target_round = None

    for round_idx in range(1, config["num_rounds"] + 1):
        pre_round_global_state = server.get_global_state()

        round_record = server.train_one_round(
            round_idx=round_idx,
            strategy=config["aggregation_strategy"],
            client_fraction=config["client_fraction"],
            aggregation_kwargs=aggregation_kwargs,
            root_update_kwargs=root_update_kwargs,
            attack_config=attack_config,
            svrfl_config=svrfl_config,
            return_client_results=config["save_client_results_each_round"],
        )

        if global_train_eval_loader is not None:
            round_record["train_metrics"] = server.evaluate(global_train_eval_loader)

        round_records.append(round_record)

        exp_logger.log_round_record(
            round_record,
            save_client_results=(
                config["save_client_results_each_round"]
                and bool(config.get("save_client_results_json_each_round", True))
            ),
            include_client_results_in_jsonl=bool(
                config.get("save_client_results_in_round_jsonl", True)
            ),
        )
        exp_logger.log_round_brief(round_record)
        exp_logger.log_attack_round_summary(round_record)

        if config.get("svrfl_enabled", False):
            log_svrfl_round_summary(exp_logger, round_record)

        if bool(config.get("class_contribution_analysis_enabled", False)):
            client_results = round_record.get("client_results", [])

            if len(client_results) == 0:
                exp_logger.warning(
                    f"Round {round_idx}: class contribution analysis skipped "
                    f"because client_results is empty."
                )
            else:
                class_contribution_mode = str(
                    config.get("class_contribution_mode", "direct")
                ).lower().strip()

                if class_contribution_mode == "shapley":
                    # round-aware seed
                    classwise_seed = int(config.get("seed", 42) + 1000 * round_idx)

                    classwise_scores = estimate_classwise_shapley_values(
                        global_model=server.global_model,
                        global_state_dict=pre_round_global_state,
                        client_results=client_results,
                        classwise_loaders=bundle.classwise_validation_loaders,
                        criterion=nn.CrossEntropyLoss(),
                        device=device,
                        method=config.get("class_contribution_shapley_method", "mc"),
                        num_mc=config.get("class_contribution_num_mc", 20),
                        seed=classwise_seed,
                        use_sample_weight=config.get("class_contribution_use_sample_weight", False),
                        max_val_batches=config.get("class_contribution_max_val_batches", None),
                        return_debug=False,
                    )

                elif class_contribution_mode == "direct":
                    classwise_scores = compute_classwise_direct_contributions(
                        global_model=server.global_model,
                        global_state_dict=pre_round_global_state,
                        client_results=client_results,
                        classwise_loaders=bundle.classwise_validation_loaders,
                        criterion=nn.CrossEntropyLoss(),
                        device=device,
                        metric=config.get("class_contribution_metric", "loss_reduction"),
                        max_val_batches=config.get("class_contribution_max_val_batches", None),
                    )

                else:
                    raise ValueError(
                        f"Unsupported class_contribution_mode: {class_contribution_mode}"
                    )

                classwise_summaries = summarize_client_classwise_contributions(
                    classwise_scores
                )

                rows = build_class_contribution_rows(
                    round_idx=round_idx,
                    round_record=round_record,
                    classwise_scores=classwise_scores,
                    classwise_summaries=classwise_summaries,
                    seed=config.get("seed", None),
                )
                class_contribution_rows_all.extend(rows)

                wide_rows = build_class_contribution_wide_rows(
                    round_idx=round_idx,
                    round_record=round_record,
                    classwise_scores=classwise_scores,
                    classwise_summaries=classwise_summaries,
                    seed=config.get("seed", None),
                )
                class_contribution_wide_rows_all.extend(wide_rows)

                long_rows = build_class_contribution_long_rows(
                    round_idx=round_idx,
                    round_record=round_record,
                    classwise_scores=classwise_scores,
                    seed=config.get("seed", None),
                )
                class_contribution_long_rows_all.extend(long_rows)

                grouped_stats = summarize_class_contribution_group_stats(rows)
                grouped_stats["round"] = int(round_idx)
                grouped_stats["class_contribution_mode"] = class_contribution_mode
                grouped_stats["noise_scale"] = None
                class_contribution_stats_by_round.append(grouped_stats)

                log_class_contribution_round_summary(
                    exp_logger=exp_logger,
                    round_idx=round_idx,
                    grouped_stats=grouped_stats,
                    mode=class_contribution_mode,
                )

        if (
            not bool(config.get("retain_client_results_after_analysis", True))
            and not bool(config.get("global_shapley_probe_enabled", False))
        ):
            round_record.pop("client_results", None)

        if early_stopping_enabled:
            metric_key = {
                "val_acc": ("validation_metrics", "acc"),
                "test_acc": ("test_metrics", "acc"),
            }.get(early_stopping_metric)
            if metric_key is None:
                raise ValueError(
                    f"Unsupported early_stopping_metric: {early_stopping_metric}"
                )
            metric_value = float(
                round_record.get(metric_key[0], {}).get(metric_key[1], float("nan"))
            )
            if math.isfinite(metric_value) and (
                metric_value > early_stopping_best_value + early_stopping_min_delta
            ):
                early_stopping_best_value = metric_value
                early_stopping_best_round = int(round_idx)
                early_stopping_rounds_since_improvement = 0
            else:
                early_stopping_rounds_since_improvement += 1

            if (
                not early_stopping_triggered
                and
                round_idx >= early_stopping_min_rounds
                and early_stopping_rounds_since_improvement >= early_stopping_patience
            ):
                early_stopping_triggered = True
                early_stopping_detected_round = int(round_idx)
                early_stopping_target_round = min(
                    int(config["num_rounds"]),
                    int(
                        math.ceil(round_idx / early_stopping_round_to_multiple)
                        * early_stopping_round_to_multiple
                    ),
                )
                exp_logger.info(
                    "Convergence detected | "
                    f"round={round_idx} | metric={early_stopping_metric} | "
                    f"best_round={early_stopping_best_round} | "
                    f"best_value={early_stopping_best_value:.6f} | "
                    f"patience={early_stopping_patience} | "
                    f"min_delta={early_stopping_min_delta} | "
                    f"rounded_stop_round={early_stopping_target_round}"
                )

            if (
                early_stopping_triggered
                and round_idx >= int(early_stopping_target_round)
            ):
                break

    # --------------------------------------------------------
    # 5. Summarize
    # --------------------------------------------------------
    exp_logger.log_section("Training Finished")

    # --------------------------------------------------------
    # 5.1 Final test prediction collection / analysis
    # --------------------------------------------------------
    exp_logger.info("Collecting final test predictions for evaluation analysis...")

    pred_bundle = collect_predictions_on_loader(
        model=server.global_model,
        data_loader=bundle.test_loader,
        device=device,
    )

    y_true = pred_bundle["y_true"]
    y_pred = pred_bundle["y_pred"]

    eval_analysis = multiclass_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=10,
    )

    exp_logger.save_eval_analysis(
        eval_analysis,
        round_idx=int(round_records[-1]["round_idx"]),
    )

    summary = summarize_round_records(round_records)
    summary.update({
        "exp_name": config["exp_name"],
        "dataset": "mnist",
        "aggregation_strategy": config["aggregation_strategy"],
        "num_rounds": len(round_records),
        "num_clients": config["n_clients"],
        "client_fraction": config["client_fraction"],
        "partition_type": config.get("partition_type", "grouped"),
        "non_iid_p": config.get("non_iid_p", None),
        "dirichlet_alpha": config.get("dirichlet_alpha", None),
        "attack_enabled": config.get("attack_enabled", False),
        "attack_type": config.get("attack_type", None),
        "num_malicious_clients": len(config.get("malicious_client_ids", [])),
        "malicious_client_ids": list(config.get("malicious_client_ids", [])),
        "svrfl_enabled": bool(config.get("svrfl_enabled", False)),
        "local_epochs": config.get("local_epochs", None),
        "local_steps": config.get("local_steps", None),
        "client_batch_size": config.get("client_batch_size", None),
        "early_stopping_enabled": early_stopping_enabled,
        "early_stopping_triggered": early_stopping_triggered,
        "early_stopping_metric": early_stopping_metric,
        "early_stopping_best_round": (
            early_stopping_best_round if early_stopping_enabled else None
        ),
        "early_stopping_best_value": (
            early_stopping_best_value if early_stopping_enabled else None
        ),
        "early_stopping_detected_round": (
            early_stopping_detected_round if early_stopping_enabled else None
        ),
        "early_stopping_target_round": (
            early_stopping_target_round if early_stopping_enabled else None
        ),
        "early_stopping_round_to_multiple": (
            early_stopping_round_to_multiple if early_stopping_enabled else None
        ),
    })

    # attach some final SVRFL summary if enabled
    if config.get("svrfl_enabled", False):
        history = server.get_history()
        svrfl_history = history.get("svrfl", [])
        if len(svrfl_history) > 0:
            last_svrfl = svrfl_history[-1]
            detector_summary = last_svrfl.get("detector_summary", {})
            utility_process_summary = last_svrfl.get("utility_process_summary", {})

            summary.update({
                "last_round_svrfl_triggered": detector_summary.get("triggered", False),
                "last_round_num_detected_free_riders": detector_summary.get("num_suspected_free_riders", 0),
                "last_round_detected_free_rider_ids": detector_summary.get("suspected_free_riders", []),
                "last_round_keep_client_ids": utility_process_summary.get("keep_client_ids", []),
                "last_round_drop_client_ids": utility_process_summary.get("drop_client_ids", []),
            })

    # --------------------------------------------------------
    # 5.2 Global Shapley separability probe
    # --------------------------------------------------------
    if bool(config.get("global_shapley_probe_enabled", False)):
        global_shapley_probe_rows = build_global_shapley_probe_rows(
            round_records=round_records,
            config=config,
        )

        global_shapley_probe_summary = summarize_global_shapley_probe_rows(
            global_shapley_probe_rows
        )
        summary["global_shapley_probe_enabled"] = True
        summary["global_shapley_probe_num_records"] = int(len(global_shapley_probe_rows))

        score_summaries = global_shapley_probe_summary.get("score_summaries", {})
        raw_sv_summary = score_summaries.get("raw_global_shapley", {})
        feature_d_summary = score_summaries.get("svrfl_feature_d", {})

        summary["global_shapley_raw_sv_auc"] = raw_sv_summary.get("auc", None)
        summary["global_shapley_raw_sv_auc_direction_invariant"] = raw_sv_summary.get(
            "auc_direction_invariant", None
        )
        summary["global_shapley_feature_d_auc"] = feature_d_summary.get("auc", None)
        summary["global_shapley_feature_d_auc_direction_invariant"] = feature_d_summary.get(
            "auc_direction_invariant", None
        )

        overlap_summary = global_shapley_probe_summary.get("round_overlap_summary", {})
        summary["global_shapley_mean_attacker_in_benign_range_ratio"] = overlap_summary.get(
            "mean_attacker_in_benign_range_ratio", None
        )
        summary["global_shapley_mean_attacker_in_benign_iqr_ratio"] = overlap_summary.get(
            "mean_attacker_in_benign_iqr_ratio", None
        )

        if bool(config.get("global_shapley_probe_save_csv", True)) and len(global_shapley_probe_rows) > 0:
            exp_logger.save_csv(
                global_shapley_probe_rows,
                config.get("global_shapley_probe_csv_name", "global_shapley_probe_records.csv"),
            )

        if bool(config.get("global_shapley_probe_save_json", True)):
            exp_logger.save_json(
                global_shapley_probe_summary,
                config.get("global_shapley_probe_summary_name", "global_shapley_probe_summary.json"),
            )

        exp_logger.info(
            f"GlobalShapleyProbe | records={len(global_shapley_probe_rows)} | "
            f"raw_sv_auc={summary.get('global_shapley_raw_sv_auc', None)} | "
            f"raw_sv_auc_inv={summary.get('global_shapley_raw_sv_auc_direction_invariant', None)} | "
            f"feature_d_auc={summary.get('global_shapley_feature_d_auc', None)} | "
            f"feature_d_auc_inv={summary.get('global_shapley_feature_d_auc_direction_invariant', None)} | "
            f"attacker_in_benign_range={summary.get('global_shapley_mean_attacker_in_benign_range_ratio', None)}"
        )

    xlsx_output_path = None

    if bool(config.get("class_contribution_analysis_enabled", False)):
        summary["class_contribution_analysis_enabled"] = True
        summary["class_contribution_num_records"] = int(len(class_contribution_rows_all))
        summary["class_contribution_num_wide_rows"] = int(len(class_contribution_wide_rows_all))
        summary["class_contribution_num_long_rows"] = int(len(class_contribution_long_rows_all))

        if bool(config.get("class_contribution_save_csv", True)) and len(class_contribution_rows_all) > 0:
            exp_logger.save_csv(
                class_contribution_rows_all,
                config.get("class_contribution_csv_name", "class_contribution_records.csv"),
            )

        if bool(config.get("class_contribution_save_wide_csv", True)) and len(class_contribution_wide_rows_all) > 0:
            exp_logger.save_csv(
                class_contribution_wide_rows_all,
                config.get("class_contribution_wide_csv_name", "class_contribution_wide.csv"),
            )

        if bool(config.get("class_contribution_save_long_csv", True)) and len(class_contribution_long_rows_all) > 0:
            exp_logger.save_csv(
                class_contribution_long_rows_all,
                config.get("class_contribution_long_csv_name", "class_contribution_long.csv"),
            )

        if len(class_contribution_stats_by_round) > 0:
            exp_logger.save_json(
                class_contribution_stats_by_round,
                "class_contribution_stats_by_round.json",
            )

        if bool(config.get("class_contribution_save_xlsx", True)):
            xlsx_output_path = save_class_contribution_views_xlsx(
                exp_dir=exp_logger.get_exp_dir(),
                wide_rows=class_contribution_wide_rows_all,
                stats_by_round=class_contribution_stats_by_round,
                xlsx_name=config.get("class_contribution_xlsx_name", "class_contribution_views.xlsx"),
            )
            if xlsx_output_path is not None:
                exp_logger.info(f"Saved class contribution Excel views to: {xlsx_output_path}")

    exp_logger.save_summary(summary)
    exp_logger.info(f"Final summary: {summary}")
    exp_logger.info(f"Experiment outputs saved under: {exp_logger.get_exp_dir()}")

    return {
        "config": config,
        "bundle": bundle,
        "server": server,
        "history": copy.deepcopy(server.get_history()),
        "summary": summary,
        "eval_analysis": eval_analysis,
        "exp_dir": exp_logger.get_exp_dir(),
        "class_contribution_xlsx_path": xlsx_output_path,
        "global_shapley_probe_rows": global_shapley_probe_rows,
        "global_shapley_probe_summary": global_shapley_probe_summary,
    }


# Configuration presets for the three MNIST free-rider conditions.


def _apply_paper_mnist_train_hparams(
    config: Dict[str, Any],
    use_paper_local_steps: bool = False,
) -> Dict[str, Any]:
    """
    Optionally align training control more closely with the paper:
        - n_clients = 20
        - client_fraction = 0.5  (10 selected each round)
        - num_rounds = 10
        - client_batch_size = 64
        - lr = 0.1
        - local_steps = 5
    """
    if not use_paper_local_steps:
        return config

    config.update({
        "n_clients": 20,
        "client_fraction": 0.5,
        "num_rounds": 10,
        "client_batch_size": 64,
        "lr": 0.1,
        "local_steps": 5,
        "local_epochs": 1,   # kept for compatibility; local_steps takes priority
    })
    return config


def get_dfr_mnist_config(
    use_paper_local_steps: bool = False,
) -> Dict[str, Any]:
    config = get_default_config()
    config.update({
        "exp_name": "mnist_dfr",
        "aggregation_strategy": "fedavg_delta",
        "attack_enabled": True,
        "attack_type": "dfr",
        "malicious_client_ids": [0, 1, 2, 3],
        "attack_start_round": 1,
        "attack_params": {
            "gamma": 1.0,
            "sigma_estimator": "rms",
            "warmup_strategy": "zero",
        },
        "svrfl_enabled": False,
    })
    return _apply_paper_mnist_train_hparams(config, use_paper_local_steps)


def get_sdfr_mnist_config(
    use_paper_local_steps: bool = False,
) -> Dict[str, Any]:
    config = get_default_config()
    config.update({
        "exp_name": "mnist_sdfr",
        "aggregation_strategy": "fedavg_delta",
        "attack_enabled": True,
        "attack_type": "sdfr",
        "malicious_client_ids": [0, 1, 2, 3],
        "attack_start_round": 1,
        "attack_params": {},
        "svrfl_enabled": False,
    })
    return _apply_paper_mnist_train_hparams(config, use_paper_local_steps)


def get_afr_mnist_config(
    use_paper_local_steps: bool = False,
) -> Dict[str, Any]:
    config = get_default_config()
    config.update({
        "exp_name": "mnist_afr",
        "aggregation_strategy": "fedavg_delta",
        "attack_enabled": True,
        "attack_type": "afr",
        "malicious_client_ids": [0, 1, 2, 3],
        "attack_start_round": 1,
        "attack_params": {
            "num_clients": 20,
            "expected_cos_beta": 0.0,
            "selected_param_fraction": 0.1,
            "egprime_estimator": "mean_abs",
            "warmup_strategy": "zero",
            "clip_l2_norm": None,
        },
        "svrfl_enabled": False,
    })
    return _apply_paper_mnist_train_hparams(config, use_paper_local_steps)


def _enable_class_contribution_shapley(config: Dict[str, Any], exp_name: str) -> Dict[str, Any]:
    config = copy.deepcopy(config)
    config.update({
        "exp_name": exp_name,
        "class_contribution_analysis_enabled": True,
        "class_contribution_mode": "shapley",
        "class_contribution_use_balanced_validation": True,
        "class_contribution_samples_per_class": 50,
        "class_contribution_shapley_method": "mc",
        "class_contribution_num_mc": 10,
        "class_contribution_use_sample_weight": False,
        "save_client_results_each_round": True,
        "svrfl_enabled": False,
    })
    return config


def get_dfr_class_contribution_shapley_config(
    use_paper_local_steps: bool = False,
) -> Dict[str, Any]:
    config = get_dfr_mnist_config(use_paper_local_steps=use_paper_local_steps)
    return _enable_class_contribution_shapley(config, "mnist_dfr_class_contribution_shapley")


def get_sdfr_class_contribution_shapley_config(
    use_paper_local_steps: bool = False,
) -> Dict[str, Any]:
    config = get_sdfr_mnist_config(use_paper_local_steps=use_paper_local_steps)
    return _enable_class_contribution_shapley(config, "mnist_sdfr_class_contribution_shapley")


def get_afr_class_contribution_shapley_config(
    use_paper_local_steps: bool = False,
) -> Dict[str, Any]:
    config = get_afr_mnist_config(use_paper_local_steps=use_paper_local_steps)
    return _enable_class_contribution_shapley(config, "mnist_afr_class_contribution_shapley")


def get_tffr_afr_class_contribution_shapley_config(
    use_paper_local_steps: bool = False,
) -> Dict[str, Any]:
    config = get_afr_class_contribution_shapley_config(use_paper_local_steps)
    config["exp_name"] = "mnist_tffr_afr_class_contribution_shapley"
    config["attack_type"] = "tffr_afr"
    return config
