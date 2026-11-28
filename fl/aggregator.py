# fl/aggregator.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


class Aggregator:
    """
    Central aggregation module for federated learning.

    Responsibilities:
        1. Aggregate client uploaded model states or deltas
        2. Support weighted / unweighted aggregation
        3. Provide utility functions for robust FL baselines
        4. Return a new global model state_dict

    Supported basic strategies in this file:
        - fedavg_state
        - fedavg_delta
        - mean_state
        - mean_delta
        - coordinate_median
        - trimmed_mean
        - multikrum_mean
        - fltrust

    Important convention:
        delta_state_dict = local_state_dict - global_state_dict
        new_global_state = global_state_dict + aggregated_delta
    """

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device

    # ============================================================
    # basic tensor / state_dict utilities
    # ============================================================
    @staticmethod
    def clone_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in state_dict.items()}

    @staticmethod
    def zeros_like_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: torch.zeros_like(v).cpu() for k, v in state_dict.items()}

    @staticmethod
    def add_state_dicts(
        a: Dict[str, torch.Tensor],
        b: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return {k: a[k] + b[k] for k in a.keys()}

    @staticmethod
    def sub_state_dicts(
        a: Dict[str, torch.Tensor],
        b: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return {k: a[k] - b[k] for k in a.keys()}

    @staticmethod
    def scale_state_dict(
        state_dict: Dict[str, torch.Tensor],
        scalar: float,
    ) -> Dict[str, torch.Tensor]:
        return {k: v.float().cpu() * float(scalar) for k, v in state_dict.items()}

    @staticmethod
    def flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        if len(state_dict) == 0:
            return torch.tensor([], dtype=torch.float32)
        return torch.cat([v.reshape(-1).float().cpu() for v in state_dict.values()], dim=0)

    @staticmethod
    def restore_state_shapes(
        flat_tensor: torch.Tensor,
        template_state_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        out = {}
        pointer = 0
        for k, v in template_state_dict.items():
            numel = v.numel()
            out[k] = flat_tensor[pointer:pointer + numel].view_as(v).clone()
            pointer += numel
        return out

    @staticmethod
    def l2_norm_state_dict(state_dict: Dict[str, torch.Tensor]) -> float:
        flat = Aggregator.flatten_state_dict(state_dict)
        if flat.numel() == 0:
            return 0.0
        return torch.norm(flat, p=2).item()

    @staticmethod
    def linf_norm_state_dict(state_dict: Dict[str, torch.Tensor]) -> float:
        flat = Aggregator.flatten_state_dict(state_dict)
        if flat.numel() == 0:
            return 0.0
        return torch.norm(flat, p=float("inf")).item()

    @staticmethod
    def cosine_similarity_state_dicts(
        a: Dict[str, torch.Tensor],
        b: Dict[str, torch.Tensor],
        eps: float = 1e-12,
    ) -> float:
        fa = Aggregator.flatten_state_dict(a)
        fb = Aggregator.flatten_state_dict(b)

        if fa.numel() == 0 or fb.numel() == 0:
            return 0.0

        na = torch.norm(fa, p=2)
        nb = torch.norm(fb, p=2)

        if na.item() < eps or nb.item() < eps:
            return 0.0

        cos = torch.dot(fa, fb) / (na * nb + eps)
        return float(cos.item())

    @staticmethod
    def relu_scalar(x: float) -> float:
        return max(0.0, float(x))

    @staticmethod
    def recover_state_from_delta(
        global_state_dict: Dict[str, torch.Tensor],
        delta_state_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        local_state = global_state + delta
        """
        return {
            k: global_state_dict[k] + delta_state_dict[k]
            for k in global_state_dict.keys()
        }

    # ============================================================
    # result extraction utilities
    # ============================================================
    @staticmethod
    def extract_num_samples(client_result: Dict[str, Any]) -> int:
        return int(client_result.get("num_samples", 0))

    @staticmethod
    def extract_client_id(client_result: Dict[str, Any]) -> int:
        return int(client_result.get("client_id", -1))

    @staticmethod
    def extract_is_malicious(client_result: Dict[str, Any]) -> bool:
        return bool(client_result.get("is_malicious", False))

    @staticmethod
    def extract_attack_name(client_result: Dict[str, Any]) -> Optional[str]:
        return client_result.get("attack_name", None)

    @staticmethod
    def extract_updated_state(client_result: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        if "updated_state_dict" not in client_result:
            raise KeyError("client_result missing key: 'updated_state_dict'")
        return client_result["updated_state_dict"]

    @staticmethod
    def extract_delta_state(client_result: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        if "delta_state_dict" not in client_result:
            raise KeyError("client_result missing key: 'delta_state_dict'")
        return client_result["delta_state_dict"]

    @staticmethod
    def extract_trained_delta_state(client_result: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        if "trained_delta_state_dict" not in client_result:
            raise KeyError("client_result missing key: 'trained_delta_state_dict'")
        return client_result["trained_delta_state_dict"]

    @staticmethod
    def extract_global_state(client_result: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        if "global_state_dict" not in client_result:
            raise KeyError("client_result missing key: 'global_state_dict'")
        return client_result["global_state_dict"]

    @staticmethod
    def normalize_weights(weights: Sequence[float]) -> List[float]:
        total = float(sum(weights))
        if total <= 0:
            raise ValueError("Sum of weights must be positive.")
        return [float(w) / total for w in weights]

    @staticmethod
    def get_sample_weights(client_results: List[Dict[str, Any]]) -> List[float]:
        weights = [Aggregator.extract_num_samples(r) for r in client_results]
        return Aggregator.normalize_weights(weights)

    @staticmethod
    def get_uniform_weights(client_results: List[Dict[str, Any]]) -> List[float]:
        n = len(client_results)
        if n == 0:
            raise ValueError("client_results is empty.")
        return [1.0 / n for _ in range(n)]

    @staticmethod
    def filter_client_results(
        client_results: List[Dict[str, Any]],
        keep_client_ids: Optional[Sequence[int]] = None,
        drop_client_ids: Optional[Sequence[int]] = None,
        keep_malicious: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """
        Helper for filtering client results before aggregation.

        Args:
            keep_client_ids: only keep these client ids
            drop_client_ids: remove these client ids
            keep_malicious:
                - True  -> keep only malicious
                - False -> keep only benign
                - None  -> keep all
        """
        filtered = copy.deepcopy(client_results)

        if keep_client_ids is not None:
            keep_set = set(keep_client_ids)
            filtered = [r for r in filtered if Aggregator.extract_client_id(r) in keep_set]

        if drop_client_ids is not None:
            drop_set = set(drop_client_ids)
            filtered = [r for r in filtered if Aggregator.extract_client_id(r) not in drop_set]

        if keep_malicious is True:
            filtered = [r for r in filtered if Aggregator.extract_is_malicious(r)]
        elif keep_malicious is False:
            filtered = [r for r in filtered if not Aggregator.extract_is_malicious(r)]

        return filtered

    # ============================================================
    # list-of-state_dict aggregation helpers
    # ============================================================
    @staticmethod
    def weighted_average_state_dicts(
        state_dicts: List[Dict[str, torch.Tensor]],
        weights: Sequence[float],
    ) -> Dict[str, torch.Tensor]:
        if len(state_dicts) == 0:
            raise ValueError("state_dicts is empty.")
        if len(state_dicts) != len(weights):
            raise ValueError("Length mismatch between state_dicts and weights.")

        weights = Aggregator.normalize_weights(weights)
        out = Aggregator.zeros_like_state_dict(state_dicts[0])

        for state, w in zip(state_dicts, weights):
            for k in out.keys():
                out[k] += state[k].float().cpu() * float(w)

        return out

    @staticmethod
    def simple_average_state_dicts(
        state_dicts: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        n = len(state_dicts)
        if n == 0:
            raise ValueError("state_dicts is empty.")
        weights = [1.0 / n for _ in range(n)]
        return Aggregator.weighted_average_state_dicts(state_dicts, weights)

    # ============================================================
    # full-model aggregation
    # ============================================================
    def aggregate_uploaded_states_fedavg(
        self,
        client_results: List[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """
        FedAvg on uploaded full local model parameters.
        Weight by client sample count.
        """
        client_states = [self.extract_updated_state(r) for r in client_results]
        weights = self.get_sample_weights(client_results)
        return self.weighted_average_state_dicts(client_states, weights)

    def aggregate_uploaded_states_mean(
        self,
        client_results: List[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """
        Simple mean on uploaded full local model parameters.
        """
        client_states = [self.extract_updated_state(r) for r in client_results]
        return self.simple_average_state_dicts(client_states)

    # ============================================================
    # delta aggregation
    # ============================================================
    def aggregate_deltas_fedavg(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        client_results: List[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate client delta_state_dict by sample-weighted averaging,
        then add averaged delta to current global state.

        Convention:
            delta = local - global
            new_global = global + avg(delta)
        """
        client_deltas = [self.extract_delta_state(r) for r in client_results]
        weights = self.get_sample_weights(client_results)

        avg_delta = self.weighted_average_state_dicts(client_deltas, weights)
        new_global_state = self.add_state_dicts(global_state_dict, avg_delta)
        return new_global_state

    def aggregate_deltas_mean(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        client_results: List[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate client deltas by simple mean, then apply to global model.
        """
        client_deltas = [self.extract_delta_state(r) for r in client_results]
        mean_delta = self.simple_average_state_dicts(client_deltas)
        new_global_state = self.add_state_dicts(global_state_dict, mean_delta)
        return new_global_state

    def aggregate_deltas_fedavg_filtered(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        client_results: List[Dict[str, Any]],
        keep_client_ids: Optional[Sequence[int]] = None,
        drop_client_ids: Optional[Sequence[int]] = None,
        keep_malicious: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        FedAvg-delta after filtering a subset of client results.
        Useful for SVRFL / client screening pipelines.
        """
        filtered_results = self.filter_client_results(
            client_results=client_results,
            keep_client_ids=keep_client_ids,
            drop_client_ids=drop_client_ids,
            keep_malicious=keep_malicious,
        )
        if len(filtered_results) == 0:
            raise ValueError("All client_results were filtered out.")
        return self.aggregate_deltas_fedavg(global_state_dict, filtered_results)

    # ============================================================
    # robust aggregation helpers on flattened deltas
    # ============================================================
    @staticmethod
    def stack_flattened_deltas(
        client_results: List[Dict[str, Any]],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Return:
            stacked_deltas: [num_clients, num_params]
            template_state_dict
        """
        if len(client_results) == 0:
            raise ValueError("client_results is empty.")

        deltas = [Aggregator.extract_delta_state(r) for r in client_results]
        template = deltas[0]
        flat_list = [Aggregator.flatten_state_dict(d) for d in deltas]
        stacked = torch.stack(flat_list, dim=0)
        return stacked, template

    def aggregate_deltas_coordinate_median(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        client_results: List[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """
        Coordinate-wise median over client deltas.
        """
        stacked, template = self.stack_flattened_deltas(client_results)
        median_delta_flat = torch.median(stacked, dim=0).values
        median_delta = self.restore_state_shapes(median_delta_flat, template)
        new_global_state = self.add_state_dicts(global_state_dict, median_delta)
        return new_global_state

    def aggregate_deltas_trimmed_mean(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        client_results: List[Dict[str, Any]],
        trim_ratio: float = 0.1,
    ) -> Dict[str, torch.Tensor]:
        """
        Coordinate-wise trimmed mean over client deltas.

        trim_ratio:
            fraction trimmed from each side.
            Example: 0.1 means trim bottom 10% and top 10%.
        """
        if not (0.0 <= trim_ratio < 0.5):
            raise ValueError("trim_ratio must be in [0, 0.5).")

        stacked, template = self.stack_flattened_deltas(client_results)
        n = stacked.size(0)
        trim_k = int(n * trim_ratio)

        sorted_vals, _ = torch.sort(stacked, dim=0)

        if trim_k == 0:
            trimmed = sorted_vals
        else:
            if 2 * trim_k >= n:
                raise ValueError("trim_ratio too large for number of clients.")
            trimmed = sorted_vals[trim_k:n - trim_k, :]

        trimmed_mean_flat = trimmed.mean(dim=0)
        trimmed_mean_delta = self.restore_state_shapes(trimmed_mean_flat, template)
        new_global_state = self.add_state_dicts(global_state_dict, trimmed_mean_delta)
        return new_global_state

    # ============================================================
    # pairwise distance / krum helpers
    # ============================================================
    @staticmethod
    def pairwise_squared_distances(flat_updates: torch.Tensor) -> torch.Tensor:
        """
        flat_updates: [n, d]
        return: [n, n], squared Euclidean distances
        """
        n = flat_updates.size(0)
        distances = torch.zeros((n, n), dtype=torch.float32)

        for i in range(n):
            for j in range(i + 1, n):
                dist = torch.sum((flat_updates[i] - flat_updates[j]) ** 2)
                distances[i, j] = dist
                distances[j, i] = dist

        return distances

    def compute_krum_scores(
        self,
        client_results: List[Dict[str, Any]],
        num_malicious: int,
    ) -> List[float]:
        """
        Compute Krum score for each client update.

        Krum score:
            sum of distances to the closest (n - f - 2) other updates

        where f = num_malicious
        """
        stacked, _ = self.stack_flattened_deltas(client_results)
        n = stacked.size(0)

        if n <= 2:
            raise ValueError("Need at least 3 clients for Krum.")
        if n - num_malicious - 2 <= 0:
            raise ValueError("Invalid num_malicious for Krum score computation.")

        dist_mat = self.pairwise_squared_distances(stacked)
        scores = []

        neighbor_count = n - num_malicious - 2

        for i in range(n):
            dists = []
            for j in range(n):
                if i != j:
                    dists.append(dist_mat[i, j].item())
            dists.sort()
            score = sum(dists[:neighbor_count])
            scores.append(score)

        return scores

    def select_krum_candidate(
        self,
        client_results: List[Dict[str, Any]],
        num_malicious: int,
    ) -> int:
        """
        Return the selected client index in client_results by Krum.
        """
        scores = self.compute_krum_scores(client_results, num_malicious)
        selected_idx = min(range(len(scores)), key=lambda i: scores[i])
        return selected_idx

    def aggregate_deltas_multikrum_mean(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        client_results: List[Dict[str, Any]],
        num_malicious: int,
        num_selected: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Simplified Multi-Krum:
            1. compute Krum scores
            2. select lowest-score updates
            3. average their deltas
            4. apply to global state

        num_selected:
            if None, use n - f
        """
        n = len(client_results)
        if n == 0:
            raise ValueError("client_results is empty.")

        if num_selected is None:
            num_selected = n - num_malicious

        if not (1 <= num_selected <= n):
            raise ValueError("num_selected must be between 1 and n.")

        scores = self.compute_krum_scores(client_results, num_malicious)
        ranked = sorted(range(n), key=lambda i: scores[i])
        chosen = ranked[:num_selected]

        chosen_results = [client_results[i] for i in chosen]
        return self.aggregate_deltas_mean(global_state_dict, chosen_results)

    # ============================================================
    # FLTrust helper utilities
    # ============================================================
    def aggregate_deltas_fltrust(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        client_results: List[Dict[str, Any]],
        root_delta_state_dict: Dict[str, torch.Tensor],
        eps: float = 1e-12,
    ) -> Dict[str, torch.Tensor]:
        """
        Basic FLTrust-style aggregation:
            1. compute trust score = ReLU(cos(client_delta, root_delta))
            2. normalize client delta norm to root delta norm
            3. weighted average normalized client deltas by trust score
            4. apply to global model
        """
        root_norm = self.l2_norm_state_dict(root_delta_state_dict)
        if root_norm < eps:
            raise ValueError("root_delta_state_dict has near-zero norm.")

        trusted_deltas = []
        trust_scores = []

        for result in client_results:
            client_delta = self.extract_delta_state(result)
            client_norm = self.l2_norm_state_dict(client_delta)
            cos = self.cosine_similarity_state_dicts(client_delta, root_delta_state_dict, eps=eps)
            trust = self.relu_scalar(cos)

            if client_norm < eps:
                scaled_delta = self.zeros_like_state_dict(client_delta)
            else:
                scale = root_norm / (client_norm + eps)
                scaled_delta = self.scale_state_dict(client_delta, scale)

            trusted_deltas.append(scaled_delta)
            trust_scores.append(trust)

        if sum(trust_scores) <= 0:
            # fallback: no trusted update, keep global model unchanged
            return self.clone_state_dict(global_state_dict)

        avg_trusted_delta = self.weighted_average_state_dicts(trusted_deltas, trust_scores)
        new_global_state = self.add_state_dicts(global_state_dict, avg_trusted_delta)
        return new_global_state

    # ============================================================
    # generic dispatch
    # ============================================================
    def aggregate(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        client_results: List[Dict[str, Any]],
        strategy: str = "fedavg_delta",
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """
        Unified aggregation entry.

        strategy options:
            - fedavg_state
            - fedavg_delta
            - mean_state
            - mean_delta
            - coordinate_median
            - trimmed_mean
            - multikrum_mean
            - fltrust
        """
        strategy = strategy.lower()

        if len(client_results) == 0:
            raise ValueError("client_results is empty.")

        if strategy == "fedavg_state":
            return self.aggregate_uploaded_states_fedavg(client_results)

        elif strategy == "fedavg_delta":
            return self.aggregate_deltas_fedavg(global_state_dict, client_results)

        elif strategy == "mean_state":
            return self.aggregate_uploaded_states_mean(client_results)

        elif strategy == "mean_delta":
            return self.aggregate_deltas_mean(global_state_dict, client_results)

        elif strategy == "coordinate_median":
            return self.aggregate_deltas_coordinate_median(global_state_dict, client_results)

        elif strategy == "trimmed_mean":
            trim_ratio = kwargs.get("trim_ratio", 0.1)
            return self.aggregate_deltas_trimmed_mean(
                global_state_dict,
                client_results,
                trim_ratio=trim_ratio,
            )

        elif strategy == "multikrum_mean":
            num_malicious = kwargs.get("num_malicious", 0)
            num_selected = kwargs.get("num_selected", None)
            return self.aggregate_deltas_multikrum_mean(
                global_state_dict,
                client_results,
                num_malicious=num_malicious,
                num_selected=num_selected,
            )

        elif strategy == "fltrust":
            root_delta_state_dict = kwargs.get("root_delta_state_dict", None)
            if root_delta_state_dict is None:
                raise ValueError("fltrust strategy requires root_delta_state_dict.")
            return self.aggregate_deltas_fltrust(
                global_state_dict,
                client_results,
                root_delta_state_dict=root_delta_state_dict,
            )

        else:
            raise ValueError(f"Unsupported aggregation strategy: {strategy}")

    # ============================================================
    # round summary
    # ============================================================
    @staticmethod
    def summarize_client_results(client_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Summarize one FL round's client-side outputs.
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
        delta_l2s = []
        delta_linfs = []

        for result in client_results:
            total_samples += int(result.get("num_samples", 0))
            if bool(result.get("is_malicious", False)):
                malicious_clients += 1

            metrics = result.get("metrics", {})
            loss = metrics.get("final_epoch_loss", None)
            acc = metrics.get("final_epoch_acc", None)
            delta_l2 = metrics.get("delta_l2_norm", None)
            delta_linf = metrics.get("delta_linf_norm", None)

            if loss is not None:
                losses.append(float(loss))
            if acc is not None:
                accs.append(float(acc))
            if delta_l2 is not None:
                delta_l2s.append(float(delta_l2))
            if delta_linf is not None:
                delta_linfs.append(float(delta_linf))

        return {
            "num_clients": len(client_results),
            "total_samples": total_samples,
            "malicious_clients": malicious_clients,
            "avg_final_epoch_loss": sum(losses) / len(losses) if len(losses) > 0 else None,
            "avg_final_epoch_acc": sum(accs) / len(accs) if len(accs) > 0 else None,
            "avg_delta_l2_norm": sum(delta_l2s) / len(delta_l2s) if len(delta_l2s) > 0 else None,
            "avg_delta_linf_norm": sum(delta_linfs) / len(delta_linfs) if len(delta_linfs) > 0 else None,
        }


# ============================================================
# convenience functional APIs
# ============================================================
def fedavg_aggregate(
    global_state_dict: Dict[str, torch.Tensor],
    client_results: List[Dict[str, Any]],
    use_delta: bool = True,
) -> Dict[str, torch.Tensor]:
    aggregator = Aggregator()
    if use_delta:
        return aggregator.aggregate_deltas_fedavg(global_state_dict, client_results)
    return aggregator.aggregate_uploaded_states_fedavg(client_results)


def coordinate_median_aggregate(
    global_state_dict: Dict[str, torch.Tensor],
    client_results: List[Dict[str, Any]],
) -> Dict[str, torch.Tensor]:
    aggregator = Aggregator()
    return aggregator.aggregate_deltas_coordinate_median(global_state_dict, client_results)


def trimmed_mean_aggregate(
    global_state_dict: Dict[str, torch.Tensor],
    client_results: List[Dict[str, Any]],
    trim_ratio: float = 0.1,
) -> Dict[str, torch.Tensor]:
    aggregator = Aggregator()
    return aggregator.aggregate_deltas_trimmed_mean(
        global_state_dict,
        client_results,
        trim_ratio=trim_ratio,
    )


def multikrum_mean_aggregate(
    global_state_dict: Dict[str, torch.Tensor],
    client_results: List[Dict[str, Any]],
    num_malicious: int,
    num_selected: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    aggregator = Aggregator()
    return aggregator.aggregate_deltas_multikrum_mean(
        global_state_dict,
        client_results,
        num_malicious=num_malicious,
        num_selected=num_selected,
    )


def fltrust_aggregate(
    global_state_dict: Dict[str, torch.Tensor],
    client_results: List[Dict[str, Any]],
    root_delta_state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    aggregator = Aggregator()
    return aggregator.aggregate_deltas_fltrust(
        global_state_dict,
        client_results,
        root_delta_state_dict=root_delta_state_dict,
    )