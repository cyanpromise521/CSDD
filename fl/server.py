# fl/server.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
import importlib
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fl.aggregator import Aggregator
from fl.client import FLClient
from svrfl.free_rider_detector import (
    compute_feature_values,
    detect_free_riders,
    summarize_detector_result,
)
from svrfl.shapley_estimator import estimate_shapley_values, summarize_shapley_values
from svrfl.utility_manager import UtilityManager, build_utility_manager, summarize_round_process


class FLServer:
    """
    Federated learning server.

    Responsibilities:
        1. Hold global model
        2. Sample participating clients each round
        3. Dispatch global model to selected clients
        4. Collect local results
        5. Optionally inject attacks to malicious client updates
        6. Aggregate client updates
        7. Evaluate global model
        8. Maintain training history
        9. Optionally run SVRFL pipeline before aggregation

    Supported use cases:
        - FedAvg
        - FLTrust
        - Coordinate Median / Trimmed Mean / Multi-Krum
        - SVRFL integration
        - update-level attack injection
    """

    def __init__(
        self,
        global_model: nn.Module,
        clients: List[FLClient],
        device: torch.device,
        aggregator: Optional[Aggregator] = None,
        test_loader: Optional[DataLoader] = None,
        validation_loader: Optional[DataLoader] = None,
        root_loader: Optional[DataLoader] = None,
        criterion: Optional[nn.Module] = None,
        client_fraction: float = 1.0,
        random_seed: int = 42,
        utility_manager: Optional[UtilityManager] = None,
    ):
        if len(clients) == 0:
            raise ValueError("clients must not be empty.")

        self.global_model = global_model.to(device)
        self.clients = clients
        self.device = device

        self.aggregator = aggregator if aggregator is not None else Aggregator(device=device)

        self.test_loader = test_loader
        self.validation_loader = validation_loader
        self.root_loader = root_loader

        self.criterion = criterion if criterion is not None else nn.CrossEntropyLoss()
        self.client_fraction = client_fraction
        self.random_seed = random_seed

        self.utility_manager = utility_manager

        self.history: Dict[str, List[Dict[str, Any]]] = {
            "rounds": [],
            "evaluations": [],
            "root_updates": [],
            "attacks": [],
            "svrfl": [],
        }

        random.seed(random_seed)
        torch.manual_seed(random_seed)

    # ============================================================
    # global model state
    # ============================================================

    def get_global_state(self) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in self.global_model.state_dict().items()
        }

    def set_global_state(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self.global_model.load_state_dict(state_dict, strict=True)

    # ============================================================
    # SVRFL config / utility manager helpers
    # ============================================================

    @staticmethod
    def get_default_svrfl_config() -> Dict[str, Any]:
        """
        Default SVRFL config.
        Disabled by default so the original project behavior remains unchanged.
        """
        return {
            "enabled": False,
            # Strict analysis mode: compute Shapley/detector scores, but never
            # feed detector, utility, or reputation decisions back to training.
            "score_only": False,

            # Shapley
            "shapley_method": "mc",          # "mc" / "exact"
            "shapley_num_mc": 30,
            "shapley_seed_offset": 0,
            "use_sample_weight": False,
            "shapley_max_val_batches": None,

            # Detector
            "detector_enabled": True,
            "detector_h": 200.0,
            "detector_eps": 1e-12,
            "detector_distance_power": 2.0,
            "detector_abs_shapley": True,
            "detector_kmeans_max_iter": 100,
            "detector_kmeans_tol": 1e-8,

            # Utility / reputation
            "utility_alpha": 0.3,
            "utility_init": 0.0,
            "reputation_init": 0.0,
            "zero_out_detected_free_riders": True,
            "strict_positive_utility": True,
            "fallback_keep_all_if_empty": True,

            # Reputation update behavior
            "apply_free_rider_penalty": True,
            "free_rider_penalty_value": 1.0,
            "accepted_reward": 1.0,
            "rejected_penalty": 0.0,
            "update_reputation_after_selection": True,

            # Aggregation filtering behavior
            "drop_detected_free_riders_from_aggregation": True,

            # Optional long-term active-pool filtering by reputation
            "use_reputation_active_pool": False,
            "strict_negative_reputation": True,

            # Logging / debug
            "return_shapley_debug": True,
        }

    def resolve_svrfl_config(
        self,
        svrfl_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cfg = self.get_default_svrfl_config()
        if svrfl_config is not None:
            cfg.update(copy.deepcopy(svrfl_config))
        return cfg

    def get_all_client_ids(self) -> List[int]:
        return sorted(int(c.client_id) for c in self.clients)

    def ensure_utility_manager(
        self,
        svrfl_config: Optional[Dict[str, Any]] = None,
    ) -> UtilityManager:
        cfg = self.resolve_svrfl_config(svrfl_config)

        if self.utility_manager is None:
            self.utility_manager = build_utility_manager(
                all_client_ids=self.get_all_client_ids(),
                alpha=cfg["utility_alpha"],
                utility_init=cfg["utility_init"],
                reputation_init=cfg["reputation_init"],
            )
        return self.utility_manager

    def get_active_clients_for_sampling(
        self,
        svrfl_config: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[FLClient], Dict[str, Any]]:
        """
        Optionally restrict candidate clients by current reputation state.
        """
        cfg = self.resolve_svrfl_config(svrfl_config)

        if cfg.get("score_only", False):
            return list(self.clients), {
                "enabled": False,
                "score_only_bypass": True,
                "candidate_client_ids": self.get_all_client_ids(),
                "active_client_ids": self.get_all_client_ids(),
                "inactive_client_ids": [],
                "fallback_used": False,
            }

        if not cfg.get("enabled", False):
            return list(self.clients), {
                "enabled": False,
                "candidate_client_ids": self.get_all_client_ids(),
                "active_client_ids": self.get_all_client_ids(),
                "inactive_client_ids": [],
                "fallback_used": False,
            }

        if not cfg.get("use_reputation_active_pool", False):
            return list(self.clients), {
                "enabled": False,
                "candidate_client_ids": self.get_all_client_ids(),
                "active_client_ids": self.get_all_client_ids(),
                "inactive_client_ids": [],
                "fallback_used": False,
            }

        utility_manager = self.ensure_utility_manager(cfg)

        active_pool_decision = utility_manager.build_active_pool_decision(
            candidate_client_ids=self.get_all_client_ids(),
            strict_negative=cfg["strict_negative_reputation"],
            round_idx=None,
            record_history=False,
        )

        active_client_ids = set(active_pool_decision["active_client_ids"])
        active_clients = [c for c in self.clients if c.client_id in active_client_ids]

        fallback_used = False
        if len(active_clients) == 0:
            active_clients = list(self.clients)
            fallback_used = True

        result = {
            "enabled": True,
            "candidate_client_ids": self.get_all_client_ids(),
            "active_client_ids": [c.client_id for c in active_clients],
            "inactive_client_ids": list(active_pool_decision["inactive_client_ids"]),
            "fallback_used": fallback_used,
        }
        return active_clients, result

    # ============================================================
    # client sampling
    # ============================================================

    def sample_clients(
        self,
        round_idx: Optional[int] = None,
        fraction: Optional[float] = None,
        min_clients: int = 1,
        candidate_clients: Optional[Sequence[FLClient]] = None,
    ) -> List[FLClient]:
        """
        Sample a subset of clients for the current round.
        """
        if fraction is None:
            fraction = self.client_fraction

        if not (0 < fraction <= 1.0):
            raise ValueError("fraction must be in (0, 1].")

        if candidate_clients is None:
            candidate_clients = self.clients

        candidate_clients = list(candidate_clients)
        if len(candidate_clients) == 0:
            raise ValueError("candidate_clients must not be empty.")

        total_clients = len(candidate_clients)
        num_selected = max(min_clients, int(total_clients * fraction))
        num_selected = min(num_selected, total_clients)

        if round_idx is not None:
            rng = random.Random(self.random_seed + round_idx)
            selected = rng.sample(candidate_clients, num_selected)
        else:
            selected = random.sample(candidate_clients, num_selected)

        return selected

    # ============================================================
    # evaluation
    # ============================================================

    @torch.no_grad()
    def evaluate(
        self,
        data_loader: DataLoader,
        model: Optional[nn.Module] = None,
        criterion: Optional[nn.Module] = None,
    ) -> Dict[str, float]:
        """
        Evaluate a model on a given dataloader.
        """
        eval_model = self.global_model if model is None else model
        eval_criterion = self.criterion if criterion is None else criterion

        eval_model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch in data_loader:
            if len(batch) < 2:
                raise ValueError(
                    "Each batch from data_loader must at least contain (inputs, targets)."
                )

            batch_x, batch_y = batch[0], batch[1]
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            logits = eval_model(batch_x)
            loss = eval_criterion(logits, batch_y)

            batch_size = batch_y.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == batch_y).sum().item()
            total_samples += batch_size

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        avg_acc = total_correct / total_samples if total_samples > 0 else 0.0

        return {
            "loss": float(avg_loss),
            "acc": float(avg_acc),
            "num_samples": int(total_samples),
        }

    def evaluate_test(self) -> Optional[Dict[str, float]]:
        if self.test_loader is None:
            return None
        return self.evaluate(self.test_loader)

    def evaluate_validation(self) -> Optional[Dict[str, float]]:
        if self.validation_loader is None:
            return None
        return self.evaluate(self.validation_loader)

    # ============================================================
    # root update for FLTrust
    # ============================================================

    def build_root_update(
        self,
        optimizer_name: str = "sgd",
        lr: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        local_epochs: int = 1,
        max_grad_norm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Train one temporary model on root_loader and return root update delta.
        Used by FLTrust.
        """
        if self.root_loader is None:
            raise ValueError("root_loader is required to build FLTrust root update.")

        temp_model = copy.deepcopy(self.global_model).to(self.device)
        temp_model.train()

        if optimizer_name.lower() == "sgd":
            optimizer = torch.optim.SGD(
                temp_model.parameters(),
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
            )
        elif optimizer_name.lower() == "adam":
            optimizer = torch.optim.Adam(
                temp_model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
            )
        else:
            raise ValueError(f"Unsupported optimizer_name: {optimizer_name}")

        initial_state = {
            k: v.detach().cpu().clone()
            for k, v in temp_model.state_dict().items()
        }

        epoch_logs = []

        for epoch in range(local_epochs):
            total_loss = 0.0
            total_correct = 0
            total_samples = 0

            for batch in self.root_loader:
                if len(batch) < 2:
                    raise ValueError(
                        "Each batch from root_loader must at least contain (inputs, targets)."
                    )

                batch_x, batch_y = batch[0], batch[1]
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                logits = temp_model(batch_x)
                loss = self.criterion(logits, batch_y)
                loss.backward()

                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(temp_model.parameters(), max_grad_norm)

                optimizer.step()

                batch_size = batch_y.size(0)
                total_loss += loss.item() * batch_size
                total_correct += (logits.argmax(dim=1) == batch_y).sum().item()
                total_samples += batch_size

            epoch_logs.append({
                "epoch": epoch + 1,
                "loss": total_loss / total_samples if total_samples > 0 else 0.0,
                "acc": total_correct / total_samples if total_samples > 0 else 0.0,
                "num_samples": total_samples,
            })

        updated_state = {
            k: v.detach().cpu().clone()
            for k, v in temp_model.state_dict().items()
        }

        delta_state = {
            k: updated_state[k] - initial_state[k]
            for k in initial_state.keys()
        }

        result = {
            "root_updated_state_dict": updated_state,
            "root_delta_state_dict": delta_state,
            "metrics": {
                "final_epoch_loss": epoch_logs[-1]["loss"] if epoch_logs else 0.0,
                "final_epoch_acc": epoch_logs[-1]["acc"] if epoch_logs else 0.0,
                "epoch_logs": epoch_logs,
            }
        }

        self.history["root_updates"].append(result)
        return result

    # ============================================================
    # attack utilities
    # ============================================================

    @staticmethod
    def _clone_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in state_dict.items()
        }

    @staticmethod
    def _compute_delta(
        global_state: Dict[str, torch.Tensor],
        local_state: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        delta = local_state - global_state
        """
        return {
            k: local_state[k] - global_state[k]
            for k in global_state.keys()
        }

    @staticmethod
    def _recover_state_from_delta(
        global_state: Dict[str, torch.Tensor],
        delta_state: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        local_state = global_state + delta
        """
        return {
            k: global_state[k] + delta_state[k]
            for k in global_state.keys()
        }

    @staticmethod
    def _flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        if len(state_dict) == 0:
            return torch.tensor([], dtype=torch.float32)
        return torch.cat([v.reshape(-1).float().cpu() for v in state_dict.values()], dim=0)

    @classmethod
    def _delta_l2_norm(cls, delta_state: Dict[str, torch.Tensor]) -> float:
        flat = cls._flatten_state_dict(delta_state)
        if flat.numel() == 0:
            return 0.0
        return torch.norm(flat, p=2).item()

    @classmethod
    def _delta_linf_norm(cls, delta_state: Dict[str, torch.Tensor]) -> float:
        flat = cls._flatten_state_dict(delta_state)
        if flat.numel() == 0:
            return 0.0
        return torch.norm(flat, p=float("inf")).item()

    def get_malicious_client_ids(
        self,
        clients: Optional[Sequence[FLClient]] = None,
    ) -> List[int]:
        """
        Get client ids marked as malicious.
        """
        if clients is None:
            clients = self.clients

        malicious_ids = []
        for client in clients:
            if getattr(client, "is_malicious", False):
                malicious_ids.append(client.client_id)
        return malicious_ids

    def _import_attack_module(self, attack_name: str):
        """
        Import attacks.<attack_name> dynamically.
        """
        module_name = f"attacks.{attack_name}"
        return importlib.import_module(module_name)

    def _call_attack_module(
        self,
        attack_name: str,
        client_result: Dict[str, Any],
        all_client_results: List[Dict[str, Any]],
        malicious_results: List[Dict[str, Any]],
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: int,
        attack_params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """
        Call an attack module in a tolerant/compatible way.

        Returns:
            attacked_delta_state_dict, extra_attack_info

        Fallback behavior:
            return original trained_delta_state_dict unchanged
        """
        if attack_params is None:
            attack_params = {}

        original_delta = self._clone_state_dict(client_result["trained_delta_state_dict"])
        attack_info = {
            "attack_applied": False,
            "attack_name": attack_name,
            "attack_params": copy.deepcopy(attack_params),
            "fallback_used": False,
            "error": None,
        }

        try:
            module = self._import_attack_module(attack_name)
        except Exception as e:
            attack_info["fallback_used"] = True
            attack_info["error"] = f"import_error: {repr(e)}"
            return original_delta, attack_info

        candidate_fn_names = [
            "attack",
            "apply_attack",
            "generate_attack",
            "poison_update",
            attack_name,
            f"apply_{attack_name}",
        ]

        fn = None
        for name in candidate_fn_names:
            if hasattr(module, name):
                fn = getattr(module, name)
                break

        if fn is None:
            attack_info["fallback_used"] = True
            attack_info["error"] = (
                f"no_callable_found_in_attacks_{attack_name}. "
                f"Tried: {candidate_fn_names}"
            )
            return original_delta, attack_info

        benign_results = [r for r in all_client_results if not r.get("is_malicious", False)]

        context = {
            "round_idx": round_idx,
            "global_state_dict": self._clone_state_dict(global_state_dict),
            "client_result": client_result,
            "all_client_results": all_client_results,
            "malicious_results": malicious_results,
            "benign_results": benign_results,
            "attack_params": attack_params,
            "server": self,
        }

        try:
            attacked = fn(context)
        except TypeError:
            try:
                attacked = fn(
                    client_result=client_result,
                    all_client_results=all_client_results,
                    malicious_results=malicious_results,
                    benign_results=benign_results,
                    global_state_dict=global_state_dict,
                    round_idx=round_idx,
                    **attack_params,
                )
            except TypeError:
                try:
                    attacked = fn(
                        client_result["trained_delta_state_dict"],
                        **attack_params,
                    )
                except Exception as e:
                    attack_info["fallback_used"] = True
                    attack_info["error"] = f"call_error: {repr(e)}"
                    return original_delta, attack_info
            except Exception as e:
                attack_info["fallback_used"] = True
                attack_info["error"] = f"call_error: {repr(e)}"
                return original_delta, attack_info
        except Exception as e:
            attack_info["fallback_used"] = True
            attack_info["error"] = f"call_error: {repr(e)}"
            return original_delta, attack_info

        attacked_delta = None

        if isinstance(attacked, dict):
            if all(torch.is_tensor(v) for v in attacked.values()):
                attacked_delta = attacked
            elif "delta_state_dict" in attacked:
                attacked_delta = attacked["delta_state_dict"]
                if isinstance(attacked.get("attack_info"), dict):
                    attack_info.update(attacked["attack_info"])
            elif "attacked_delta_state_dict" in attacked:
                attacked_delta = attacked["attacked_delta_state_dict"]
                if isinstance(attacked.get("attack_info"), dict):
                    attack_info.update(attacked["attack_info"])

        if attacked_delta is None:
            attack_info["fallback_used"] = True
            attack_info["error"] = "unsupported_attack_return_type"
            return original_delta, attack_info

        attacked_delta = self._clone_state_dict(attacked_delta)
        attack_info["attack_applied"] = True
        return attacked_delta, attack_info

    def inject_attacks(
        self,
        client_results: List[Dict[str, Any]],
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: int,
        attack_config: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Inject attacks into malicious client results after local training.
        """
        if attack_config is None:
            attack_config = {}

        enabled = attack_config.get("enabled", False)
        attack_type = attack_config.get("type", None)
        attack_params = attack_config.get("params", {}) or {}
        attack_start_round = attack_config.get("attack_start_round", 1)

        attacked_results = copy.deepcopy(client_results)

        round_attack_summary = {
            "round_idx": round_idx,
            "enabled": enabled,
            "attack_type": attack_type,
            "attack_start_round": attack_start_round,
            "attack_params": copy.deepcopy(attack_params),
            "num_selected_clients": len(client_results),
            "num_malicious_selected": 0,
            "malicious_client_ids": [],
            "per_client": [],
        }

        if not enabled or attack_type is None or round_idx < attack_start_round:
            return attacked_results, round_attack_summary

        malicious_results = [r for r in attacked_results if r.get("is_malicious", False)]
        round_attack_summary["num_malicious_selected"] = len(malicious_results)
        round_attack_summary["malicious_client_ids"] = [r["client_id"] for r in malicious_results]

        if len(malicious_results) == 0:
            return attacked_results, round_attack_summary

        for result in attacked_results:
            if not result.get("is_malicious", False):
                continue

            client_id = result["client_id"]
            if attack_type == "tffr_afr":
                # This client substitutes its upload before handing it to the server.
                attack_info = result.get("metadata", {}).get("attack_info", {})
                if (
                    result.get("attack_name") != attack_type
                    or attack_info.get("upload_source") != "tffr_afr"
                    or attack_info.get("method") != "afr"
                    or not attack_info.get("attack_applied")
                    or "trained_state_dict" in result
                    or "trained_delta_state_dict" in result
                ):
                    raise ValueError(f"Missing or invalid TFFR-AFR upload from client {client_id}.")
                before_l2 = attack_info["before_l2"]
                before_linf = attack_info["before_linf"]
                attacked_delta = result["delta_state_dict"]
            else:
                before_delta = self._clone_state_dict(result["trained_delta_state_dict"])
                before_l2 = self._delta_l2_norm(before_delta)
                before_linf = self._delta_linf_norm(before_delta)
                attacked_delta, attack_info = self._call_attack_module(
                    attack_name=attack_type,
                    client_result=result,
                    all_client_results=attacked_results,
                    malicious_results=malicious_results,
                    global_state_dict=global_state_dict,
                    round_idx=round_idx,
                    attack_params=attack_params,
                )
                attacked_state = self._recover_state_from_delta(global_state_dict, attacked_delta)
                result["updated_state_dict"] = self._clone_state_dict(attacked_state)
                result["delta_state_dict"] = self._clone_state_dict(attacked_delta)

            result["attack_name"] = attack_type

            after_l2 = self._delta_l2_norm(attacked_delta)
            after_linf = self._delta_linf_norm(attacked_delta)
            result.setdefault("metrics", {})
            result["metrics"]["delta_l2_norm"] = after_l2
            result["metrics"]["delta_linf_norm"] = after_linf
            result["metrics"]["attack_delta_l2_norm_before"] = before_l2
            result["metrics"]["attack_delta_linf_norm_before"] = before_linf
            result["metrics"]["attack_delta_l2_norm_after"] = after_l2
            result["metrics"]["attack_delta_linf_norm_after"] = after_linf

            result.setdefault("metadata", {})
            result["metadata"]["attack_info"] = copy.deepcopy(attack_info)

            round_attack_summary["per_client"].append({
                "client_id": client_id,
                "attack_name": attack_type,
                "before_l2": before_l2,
                "after_l2": after_l2,
                "before_linf": before_linf,
                "after_linf": after_linf,
                "attack_info": copy.deepcopy(attack_info),
            })

        self.history["attacks"].append(copy.deepcopy(round_attack_summary))
        return attacked_results, round_attack_summary

    # ============================================================
    # helpers for filtering
    # ============================================================

    def filter_client_results(
        self,
        client_results: List[Dict[str, Any]],
        keep_client_ids: Optional[Sequence[int]] = None,
        drop_client_ids: Optional[Sequence[int]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Utility helper for filtering suspicious clients.
        """
        filtered = client_results

        if keep_client_ids is not None:
            keep_set = set(int(cid) for cid in keep_client_ids)
            filtered = [r for r in filtered if int(r["client_id"]) in keep_set]

        if drop_client_ids is not None:
            drop_set = set(int(cid) for cid in drop_client_ids)
            filtered = [r for r in filtered if int(r["client_id"]) not in drop_set]

        return filtered

    def aggregate_after_filtering(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        client_results: List[Dict[str, Any]],
        strategy: str = "fedavg_delta",
        keep_client_ids: Optional[Sequence[int]] = None,
        drop_client_ids: Optional[Sequence[int]] = None,
        aggregation_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate after filtering suspicious clients.
        Useful for SVRFL detector integration.
        """
        if aggregation_kwargs is None:
            aggregation_kwargs = {}

        filtered_results = self.filter_client_results(
            client_results=client_results,
            keep_client_ids=keep_client_ids,
            drop_client_ids=drop_client_ids,
        )

        if len(filtered_results) == 0:
            raise ValueError("All client_results were filtered out.")

        new_global_state = self.aggregator.aggregate(
            global_state_dict=global_state_dict,
            client_results=filtered_results,
            strategy=strategy,
            **aggregation_kwargs,
        )
        return new_global_state

    # ============================================================
    # SVRFL one-round pipeline
    # ============================================================

    def run_svrfl_pipeline(
        self,
        round_idx: int,
        global_state_dict: Dict[str, torch.Tensor],
        client_results: List[Dict[str, Any]],
        strategy: str,
        aggregation_kwargs: Optional[Dict[str, Any]] = None,
        svrfl_config: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """
        Run:
            1. Shapley estimation
            2. Free-rider detection
            3. Utility / reputation update
            4. Filtered aggregation
        """
        if aggregation_kwargs is None:
            aggregation_kwargs = {}

        cfg = self.resolve_svrfl_config(svrfl_config)

        if self.validation_loader is None:
            raise ValueError("SVRFL requires validation_loader to estimate Shapley values.")

        participating_client_ids = [int(r["client_id"]) for r in client_results]

        shapley_seed = int(self.random_seed + cfg["shapley_seed_offset"] + round_idx)
        self._synchronize_cuda_for_timing()
        shapley_started = time.perf_counter()
        shapley_out = estimate_shapley_values(
            global_model=self.global_model,
            global_state_dict=global_state_dict,
            client_results=client_results,
            val_loader=self.validation_loader,
            criterion=self.criterion,
            device=self.device,
            method=cfg["shapley_method"],
            num_mc=cfg["shapley_num_mc"],
            seed=shapley_seed,
            use_sample_weight=cfg["use_sample_weight"],
            max_val_batches=cfg["shapley_max_val_batches"],
            return_debug=cfg["return_shapley_debug"],
        )
        self._synchronize_cuda_for_timing()
        shapley_seconds = time.perf_counter() - shapley_started

        if cfg["return_shapley_debug"]:
            shapley_dict, shapley_debug = shapley_out
        else:
            shapley_dict = shapley_out
            shapley_debug = None

        # ------------------------------------------------------------
        # Global Shapley probe:
        # keep a raw copy before detector / utility / zero-out processing.
        # This copy is only for analysis and does not affect SVRFL.
        # ------------------------------------------------------------

        raw_shapley_dict = copy.deepcopy(shapley_dict)

        self._synchronize_cuda_for_timing()
        detector_started = time.perf_counter()
        detector_enabled = bool(cfg.get("detector_enabled", True))
        if detector_enabled:
            detector_result = detect_free_riders(
                client_results=client_results,
                global_state_dict=global_state_dict,
                shapley_dict=shapley_dict,
                h=cfg["detector_h"],
                eps=cfg["detector_eps"],
                distance_power=cfg["detector_distance_power"],
                abs_shapley=cfg["detector_abs_shapley"],
                kmeans_max_iter=cfg["detector_kmeans_max_iter"],
                kmeans_tol=cfg["detector_kmeans_tol"],
            )
            detector_result["enabled"] = True
        else:
            # Pure scoring path for AUC experiments: compute the published
            # score components, but do not run K-means, thresholding, or any
            # client classification decision.
            feature_values, cosine_distances = compute_feature_values(
                client_results=client_results,
                global_state_dict=global_state_dict,
                shapley_dict=shapley_dict,
                eps=cfg["detector_eps"],
                distance_power=cfg["detector_distance_power"],
                abs_shapley=cfg["detector_abs_shapley"],
            )
            detector_result = {
                "enabled": False,
                "triggered": False,
                "suspected_free_riders": [],
                "feature_values": feature_values,
                "cosine_distances": cosine_distances,
                "cluster_labels": {},
                "cluster_centroids": [],
                "cluster_to_client_ids": {0: [], 1: []},
                "decision": None,
            }
        self._synchronize_cuda_for_timing()
        detector_score_seconds = time.perf_counter() - detector_started

        detected_free_riders = list(detector_result["suspected_free_riders"])

        if cfg.get("score_only", False):
            # Deliberately do not create/use UtilityManager here.  This makes
            # score computation structurally independent from all feedback.
            utility_snapshot = {
                cid: float(cfg["utility_init"]) for cid in self.get_all_client_ids()
            }
            reputation_snapshot = {
                cid: float(cfg["reputation_init"]) for cid in self.get_all_client_ids()
            }
            process_record = {
                "round_idx": round_idx,
                "participating_client_ids": list(participating_client_ids),
                "free_rider_ids": list(detected_free_riders),
                "penalty_record": None,
                "utility_record": None,
                "aggregation_decision": {
                    "keep_client_ids": list(participating_client_ids),
                    "drop_client_ids": [],
                    "fallback_used": False,
                    "score_only": True,
                },
                "reputation_update_record": None,
                "utility_scores_snapshot": utility_snapshot,
                "reputation_scores_snapshot": reputation_snapshot,
                "feedback_applied": False,
            }
            final_keep_client_ids = list(participating_client_ids)
            final_drop_client_ids: List[int] = []
            filtered_client_results = list(client_results)
            active_pool_summary = {
                "enabled": False,
                "score_only_bypass": True,
                "active_client_ids": self.get_all_client_ids(),
                "inactive_client_ids": [],
            }
        else:
            utility_manager = self.ensure_utility_manager(cfg)
            process_record = utility_manager.process_round(
                participating_client_ids=participating_client_ids,
                shapley_dict=shapley_dict,
                free_rider_ids=detected_free_riders,
                zero_out_detected_free_riders=cfg["zero_out_detected_free_riders"],
                strict_positive_utility=cfg["strict_positive_utility"],
                fallback_keep_all_if_empty=cfg["fallback_keep_all_if_empty"],
                free_rider_penalty_value=cfg["free_rider_penalty_value"],
                apply_free_rider_penalty=cfg["apply_free_rider_penalty"],
                accepted_reward=cfg["accepted_reward"],
                rejected_penalty=cfg["rejected_penalty"],
                update_reputation_after_selection=cfg["update_reputation_after_selection"],
                round_idx=round_idx,
            )

            keep_set = set(int(cid) for cid in process_record["aggregation_decision"]["keep_client_ids"])
            if cfg["drop_detected_free_riders_from_aggregation"]:
                keep_set -= set(int(cid) for cid in detected_free_riders)
            final_keep_client_ids = sorted(keep_set)
            final_drop_client_ids = [
                cid for cid in participating_client_ids if cid not in keep_set
            ]
            if not final_keep_client_ids:
                if cfg["fallback_keep_all_if_empty"]:
                    final_keep_client_ids = list(participating_client_ids)
                    final_drop_client_ids = []
                else:
                    raise ValueError("SVRFL filtering removed all client_results.")
            filtered_client_results = self.filter_client_results(
                client_results=client_results,
                keep_client_ids=final_keep_client_ids,
            )
            active_pool_summary = None
            if cfg["use_reputation_active_pool"]:
                active_pool_summary = utility_manager.build_active_pool_decision(
                    candidate_client_ids=self.get_all_client_ids(),
                    strict_negative=cfg["strict_negative_reputation"],
                    round_idx=round_idx,
                    record_history=False,
                )

        self._synchronize_cuda_for_timing()
        aggregation_started = time.perf_counter()
        new_global_state = self.aggregator.aggregate(
            global_state_dict=global_state_dict,
            client_results=filtered_client_results,
            strategy=strategy,
            **aggregation_kwargs,
        )
        self._synchronize_cuda_for_timing()
        aggregation_seconds = time.perf_counter() - aggregation_started

        detector_summary = summarize_detector_result(detector_result)
        detector_summary["enabled"] = detector_enabled
        svrfl_round_summary = {
            "enabled": True,
            "score_only": bool(cfg.get("score_only", False)),
            "feedback_applied": not bool(cfg.get("score_only", False)),
            "config": copy.deepcopy(cfg),
            "participating_client_ids": list(participating_client_ids),

            "raw_shapley_values": copy.deepcopy(raw_shapley_dict),
            "raw_shapley_summary": summarize_shapley_values(raw_shapley_dict),

            # keep old field name for backward compatibility
            "shapley_values": copy.deepcopy(shapley_dict),
            "shapley_summary": summarize_shapley_values(shapley_dict),
            "shapley_debug": copy.deepcopy(shapley_debug),

            "detector_result": copy.deepcopy(detector_result),
            "detector_summary": detector_summary,

            "utility_process_record": copy.deepcopy(process_record),
            "utility_process_summary": summarize_round_process(process_record),

            "keep_client_ids_before_detector_drop": list(process_record["aggregation_decision"]["keep_client_ids"]),
            "final_keep_client_ids": list(final_keep_client_ids),
            "final_drop_client_ids": list(final_drop_client_ids),

            "num_kept_for_aggregation": len(final_keep_client_ids),
            "num_dropped_before_aggregation": len(final_drop_client_ids),

            "filtered_client_summary": self.aggregator.summarize_client_results(filtered_client_results),
            "active_pool_summary": copy.deepcopy(active_pool_summary),
            "timing": {
                "shapley_seconds": float(shapley_seconds),
                "detector_score_seconds": float(detector_score_seconds),
                "aggregation_seconds": float(aggregation_seconds),
            },
        }

        self.history["svrfl"].append(copy.deepcopy(svrfl_round_summary))
        return new_global_state, svrfl_round_summary

    # ============================================================
    # one round training
    # ============================================================

    def train_one_round(
        self,
        round_idx: int,
        strategy: str = "fedavg_delta",
        selected_clients: Optional[List[FLClient]] = None,
        client_fraction: Optional[float] = None,
        aggregation_kwargs: Optional[Dict[str, Any]] = None,
        root_update_kwargs: Optional[Dict[str, Any]] = None,
        attack_config: Optional[Dict[str, Any]] = None,
        svrfl_config: Optional[Dict[str, Any]] = None,
        return_client_results: bool = True,
    ) -> Dict[str, Any]:
        """
        Run a full FL round:
            1. sample clients
            2. broadcast global model
            3. collect local updates
            4. optionally inject attacks to malicious results
            5. optionally run SVRFL pipeline
            6. aggregate
            7. evaluate
        """
        if aggregation_kwargs is None:
            aggregation_kwargs = {}
        if root_update_kwargs is None:
            root_update_kwargs = {}

        self._synchronize_cuda_for_timing()
        round_started = time.perf_counter()

        resolved_svrfl_config = self.resolve_svrfl_config(svrfl_config)

        candidate_clients, sampling_pool_summary = self.get_active_clients_for_sampling(
            resolved_svrfl_config
        )

        if selected_clients is None:
            selected_clients = self.sample_clients(
                round_idx=round_idx,
                fraction=client_fraction,
                candidate_clients=candidate_clients,
            )

        global_state = self.get_global_state()

        client_results = []
        selected_client_ids = []

        client_training_started = time.perf_counter()
        for client in selected_clients:
            result = client.local_update_with_stats(
                global_state_dict=global_state,
                round_idx=round_idx,
            )
            client_results.append(result)
            selected_client_ids.append(client.client_id)
        self._synchronize_cuda_for_timing()
        client_training_seconds = time.perf_counter() - client_training_started

        if len(client_results) == 0:
            raise ValueError("No client results collected in this round.")

        attack_started = time.perf_counter()
        client_results, attack_round_summary = self.inject_attacks(
            client_results=client_results,
            global_state_dict=global_state,
            round_idx=round_idx,
            attack_config=attack_config,
        )
        self._synchronize_cuda_for_timing()
        attack_generation_seconds = time.perf_counter() - attack_started

        if strategy.lower() == "fltrust":
            root_result = self.build_root_update(**root_update_kwargs)
            aggregation_kwargs = dict(aggregation_kwargs)
            aggregation_kwargs["root_delta_state_dict"] = root_result["root_delta_state_dict"]

        svrfl_round_summary = None
        if resolved_svrfl_config.get("enabled", False):
            new_global_state, svrfl_round_summary = self.run_svrfl_pipeline(
                round_idx=round_idx,
                global_state_dict=global_state,
                client_results=client_results,
                strategy=strategy,
                aggregation_kwargs=aggregation_kwargs,
                svrfl_config=resolved_svrfl_config,
            )
        else:
            self._synchronize_cuda_for_timing()
            aggregation_started = time.perf_counter()
            new_global_state = self.aggregator.aggregate(
                global_state_dict=global_state,
                client_results=client_results,
                strategy=strategy,
                **aggregation_kwargs,
            )
            self._synchronize_cuda_for_timing()
            aggregation_seconds = time.perf_counter() - aggregation_started

        self.set_global_state(new_global_state)

        round_summary = self.aggregator.summarize_client_results(client_results)
        validation_started = time.perf_counter()
        test_metrics = self.evaluate_test()
        val_metrics = self.evaluate_validation()
        self._synchronize_cuda_for_timing()
        validation_seconds = time.perf_counter() - validation_started

        svrfl_timing = (svrfl_round_summary or {}).get("timing", {})
        aggregation_seconds = float(
            svrfl_timing.get("aggregation_seconds", locals().get("aggregation_seconds", 0.0))
        )
        round_total_seconds = time.perf_counter() - round_started
        timing = {
            "client_training_seconds": float(client_training_seconds),
            "attack_generation_seconds": float(attack_generation_seconds),
            "shapley_seconds": float(svrfl_timing.get("shapley_seconds", 0.0)),
            "detector_score_seconds": float(svrfl_timing.get("detector_score_seconds", 0.0)),
            "aggregation_seconds": aggregation_seconds,
            "validation_seconds": float(validation_seconds),
            "io_seconds": 0.0,
            "round_total_seconds": float(round_total_seconds),
        }

        round_record = {
            "round_idx": round_idx,
            "strategy": strategy,

            "selected_client_ids": selected_client_ids,
            "num_selected_clients": len(selected_clients),

            "sampling_pool_summary": sampling_pool_summary,

            "malicious_client_ids": [r["client_id"] for r in client_results if r.get("is_malicious", False)],
            "num_malicious_selected": sum(1 for r in client_results if r.get("is_malicious", False)),

            "attack_summary": attack_round_summary,
            "client_summary": round_summary,

            "svrfl_summary": copy.deepcopy(svrfl_round_summary),

            "test_metrics": test_metrics,
            "validation_metrics": val_metrics,
            "timing": timing,
        }

        if return_client_results:
            round_record["client_results"] = client_results

        self.history["rounds"].append(round_record)

        if test_metrics is not None or val_metrics is not None:
            self.history["evaluations"].append({
                "round_idx": round_idx,
                "test_metrics": test_metrics,
                "validation_metrics": val_metrics,
            })

        return round_record

    def _synchronize_cuda_for_timing(self) -> None:
        """Synchronize only at coarse timing boundaries when this server uses CUDA."""
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    # ============================================================
    # full training loop
    # ============================================================

    def train(
        self,
        num_rounds: int,
        strategy: str = "fedavg_delta",
        client_fraction: Optional[float] = None,
        aggregation_kwargs: Optional[Dict[str, Any]] = None,
        root_update_kwargs: Optional[Dict[str, Any]] = None,
        attack_config: Optional[Dict[str, Any]] = None,
        svrfl_config: Optional[Dict[str, Any]] = None,
        eval_every: int = 1,
        verbose: bool = True,
        return_client_results: bool = False,
    ) -> Dict[str, Any]:
        """
        Run multiple FL rounds.
        """
        if num_rounds <= 0:
            raise ValueError("num_rounds must be positive.")

        records = []

        for round_idx in range(1, num_rounds + 1):
            record = self.train_one_round(
                round_idx=round_idx,
                strategy=strategy,
                client_fraction=client_fraction,
                aggregation_kwargs=aggregation_kwargs,
                root_update_kwargs=root_update_kwargs,
                attack_config=attack_config,
                svrfl_config=svrfl_config,
                return_client_results=return_client_results,
            )

            if verbose:
                msg = self.format_round_log(record)
                print(msg)

            if eval_every > 0 and round_idx % eval_every == 0:
                pass

            records.append(record)

        return {
            "final_global_state_dict": self.get_global_state(),
            "history": self.history,
            "round_records": records,
        }

    # ============================================================
    # logging / summary
    # ============================================================

    @staticmethod
    def format_metric(metrics: Optional[Dict[str, Any]], prefix: str = "") -> str:
        if metrics is None:
            return f"{prefix}None"

        loss = metrics.get("loss", None)
        acc = metrics.get("acc", None)
        num_samples = metrics.get("num_samples", None)

        parts = []
        if loss is not None:
            parts.append(f"loss={loss:.4f}")
        if acc is not None:
            parts.append(f"acc={acc:.4f}")
        if num_samples is not None:
            parts.append(f"n={num_samples}")

        return prefix + ", ".join(parts)

    def format_round_log(self, round_record: Dict[str, Any]) -> str:
        round_idx = round_record["round_idx"]
        strategy = round_record["strategy"]
        num_selected = round_record["num_selected_clients"]
        num_malicious = round_record.get("num_malicious_selected", 0)
        client_summary = round_record["client_summary"]
        test_metrics = round_record["test_metrics"]
        val_metrics = round_record["validation_metrics"]
        attack_summary = round_record.get("attack_summary", None)
        svrfl_summary = round_record.get("svrfl_summary", None)

        avg_client_loss = client_summary.get("avg_final_epoch_loss", None)
        avg_client_acc = client_summary.get("avg_final_epoch_acc", None)

        base_msg = (
            f"Round {round_idx:03d} | "
            f"strategy={strategy} | "
            f"selected={num_selected} | "
            f"malicious={num_malicious}"
        )

        if avg_client_loss is not None:
            base_msg += f" | client_loss={avg_client_loss:.4f}"
        if avg_client_acc is not None:
            base_msg += f" | client_acc={avg_client_acc:.4f}"

        if attack_summary is not None and attack_summary.get("enabled", False):
            attack_type = attack_summary.get("attack_type", None)
            if attack_type is not None:
                base_msg += f" | attack={attack_type}"

        if svrfl_summary is not None and svrfl_summary.get("enabled", False):
            detector_summary = svrfl_summary.get("detector_summary", {})
            num_fr = detector_summary.get("num_suspected_free_riders", 0)
            kept = svrfl_summary.get("num_kept_for_aggregation", None)

            base_msg += " | svrfl=on"
            base_msg += f" | fr_detected={num_fr}"
            if kept is not None:
                base_msg += f" | kept={kept}"

        test_msg = self.format_metric(test_metrics, prefix=" | test: ")
        val_msg = self.format_metric(val_metrics, prefix=" | val: ")

        return base_msg + test_msg + val_msg

    def get_history(self) -> Dict[str, List[Dict[str, Any]]]:
        return self.history

    def get_latest_round_record(self) -> Optional[Dict[str, Any]]:
        if len(self.history["rounds"]) == 0:
            return None
        return self.history["rounds"][-1]


# ============================================================
# Factory
# ============================================================

def build_server(
    global_model: nn.Module,
    clients: List[FLClient],
    device: torch.device,
    aggregator: Optional[Aggregator] = None,
    test_loader: Optional[DataLoader] = None,
    validation_loader: Optional[DataLoader] = None,
    root_loader: Optional[DataLoader] = None,
    criterion: Optional[nn.Module] = None,
    client_fraction: float = 1.0,
    random_seed: int = 42,
    utility_manager: Optional[UtilityManager] = None,
) -> FLServer:
    return FLServer(
        global_model=global_model,
        clients=clients,
        device=device,
        aggregator=aggregator,
        test_loader=test_loader,
        validation_loader=validation_loader,
        root_loader=root_loader,
        criterion=criterion,
        client_fraction=client_fraction,
        random_seed=random_seed,
        utility_manager=utility_manager,
    )
