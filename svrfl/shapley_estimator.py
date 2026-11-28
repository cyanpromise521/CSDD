# svrfl/shapley_estimator.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
import math
import random
from itertools import combinations
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


ClientResult = Dict[str, Any]
StateDict = Dict[str, torch.Tensor]


# ============================================================
# Basic state_dict utilities
# ============================================================

def clone_state_dict(state_dict: Mapping[str, torch.Tensor]) -> StateDict:
    """
    Deep clone a state_dict to CPU tensors.
    """
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def zeros_like_state_dict(state_dict: Mapping[str, torch.Tensor]) -> StateDict:
    """
    Create a zero state_dict using the same keys/shapes/dtypes.
    """
    return {k: torch.zeros_like(v).cpu() for k, v in state_dict.items()}


def add_state_dicts(
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
) -> StateDict:
    """
    Elementwise addition: out = a + b
    """
    return {k: a[k].detach().cpu() + b[k].detach().cpu() for k in a.keys()}


def scale_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    scalar: float,
) -> StateDict:
    """
    Multiply each tensor by scalar.
    """
    return {k: v.detach().float().cpu() * float(scalar) for k, v in state_dict.items()}


def flatten_state_dict(state_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """
    Flatten a state_dict into one 1D float tensor.
    """
    if len(state_dict) == 0:
        return torch.tensor([], dtype=torch.float32)
    return torch.cat([v.reshape(-1).float().cpu() for v in state_dict.values()], dim=0)


def l2_norm_state_dict(state_dict: Mapping[str, torch.Tensor]) -> float:
    """
    L2 norm of flattened state_dict.
    """
    flat = flatten_state_dict(state_dict)
    if flat.numel() == 0:
        return 0.0
    return float(torch.norm(flat, p=2).item())


# ============================================================
# Client-result extraction helpers
# ============================================================

def extract_client_id(client_result: ClientResult) -> int:
    if "client_id" not in client_result:
        raise KeyError("client_result missing key: 'client_id'")
    return int(client_result["client_id"])


def extract_num_samples(client_result: ClientResult) -> int:
    return int(client_result.get("num_samples", 0))


def extract_delta_state(client_result: ClientResult) -> StateDict:
    if "delta_state_dict" not in client_result:
        raise KeyError("client_result missing key: 'delta_state_dict'")
    return client_result["delta_state_dict"]


def extract_updated_state(client_result: ClientResult) -> StateDict:
    if "updated_state_dict" not in client_result:
        raise KeyError("client_result missing key: 'updated_state_dict'")
    return client_result["updated_state_dict"]


def client_results_to_id_map(client_results: Sequence[ClientResult]) -> Dict[int, ClientResult]:
    """
    Convert a list of client results to a dict indexed by client_id.
    """
    out: Dict[int, ClientResult] = {}
    for r in client_results:
        cid = extract_client_id(r)
        out[cid] = r
    return out


def extract_client_ids(client_results: Sequence[ClientResult]) -> List[int]:
    return [extract_client_id(r) for r in client_results]


def subset_client_results_by_ids(
    client_results: Sequence[ClientResult],
    client_ids: Sequence[int],
) -> List[ClientResult]:
    """
    Keep order of input client_ids.
    """
    id_map = client_results_to_id_map(client_results)
    out: List[ClientResult] = []
    for cid in client_ids:
        if int(cid) not in id_map:
            raise KeyError(f"client_id {cid} not found in client_results")
        out.append(id_map[int(cid)])
    return out


# ============================================================
# Model cloning / coalition construction
# ============================================================

def clone_model_with_state(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    device: Union[str, torch.device],
) -> nn.Module:
    """
    Deep copy model and load given state_dict.
    """
    new_model = copy.deepcopy(model)
    new_model.load_state_dict(clone_state_dict(state_dict), strict=True)
    new_model.to(device)
    new_model.eval()
    return new_model


def aggregate_coalition_delta(
    coalition_results: Sequence[ClientResult],
    use_sample_weight: bool = False,
) -> StateDict:
    """
    Aggregate client deltas for a coalition.

    If use_sample_weight=False:
        average delta across coalition members

    If use_sample_weight=True:
        weighted average by client num_samples
    """
    coalition_results = list(coalition_results)
    if len(coalition_results) == 0:
        return {}

    first_delta = extract_delta_state(coalition_results[0])
    agg = zeros_like_state_dict(first_delta)

    if use_sample_weight:
        weights = [max(extract_num_samples(r), 0) for r in coalition_results]
        total_weight = float(sum(weights))
        if total_weight <= 0.0:
            weights = [1.0 for _ in coalition_results]
            total_weight = float(len(coalition_results))

        for r, w in zip(coalition_results, weights):
            delta = extract_delta_state(r)
            for k in agg.keys():
                agg[k] += delta[k].detach().float().cpu() * (float(w) / total_weight)
        return agg

    scale = 1.0 / float(len(coalition_results))
    for r in coalition_results:
        delta = extract_delta_state(r)
        for k in agg.keys():
            agg[k] += delta[k].detach().float().cpu() * scale

    return agg


def build_coalition_state(
    global_state_dict: Mapping[str, torch.Tensor],
    coalition_results: Sequence[ClientResult],
    use_sample_weight: bool = False,
) -> StateDict:
    """
    Build coalition model state:
        coalition_state = global_state + aggregated_delta

    This aligns with the current project where client_result already
    contains delta_state_dict = local_state - global_state.
    """
    global_state = clone_state_dict(global_state_dict)

    if len(coalition_results) == 0:
        return global_state

    agg_delta = aggregate_coalition_delta(
        coalition_results=coalition_results,
        use_sample_weight=use_sample_weight,
    )

    coalition_state: StateDict = {}
    for k in global_state.keys():
        coalition_state[k] = global_state[k].detach().cpu() + agg_delta[k].detach().cpu()

    return coalition_state


# ============================================================
# Evaluation helpers
# ============================================================

@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    data_loader: Iterable,
    criterion: nn.Module,
    device: Union[str, torch.device],
    max_val_batches: Optional[int] = None,
) -> float:
    """
    Average loss over a dataloader.
    """
    device = torch.device(device)
    model.eval()

    total_loss = 0.0
    total_samples = 0

    for batch_idx, batch in enumerate(data_loader):
        if max_val_batches is not None and batch_idx >= max_val_batches:
            break

        x, y = batch
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        bs = int(y.size(0))
        total_loss += float(loss.item()) * bs
        total_samples += bs

    if total_samples == 0:
        return 0.0
    return float(total_loss / total_samples)


@torch.no_grad()
def evaluate_model_on_loader(
    model: nn.Module,
    data_loader: Iterable,
    criterion: nn.Module,
    device: Union[str, torch.device],
    max_val_batches: Optional[int] = None,
) -> Dict[str, float]:
    """
    Unified evaluation on one loader.

    Returns:
        {
            "loss": float,
            "acc": float,
            "num_samples": int,
        }
    """
    device = torch.device(device)
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_idx, batch in enumerate(data_loader):
        if max_val_batches is not None and batch_idx >= max_val_batches:
            break

        x, y = batch
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        preds = torch.argmax(logits, dim=1)
        correct = int((preds == y).sum().item())
        bs = int(y.size(0))

        total_loss += float(loss.item()) * bs
        total_correct += correct
        total_samples += bs

    if total_samples == 0:
        return {
            "loss": 0.0,
            "acc": 0.0,
            "num_samples": 0.0,
        }

    return {
        "loss": float(total_loss / total_samples),
        "acc": float(total_correct / total_samples),
        "num_samples": float(total_samples),
    }


@torch.no_grad()
def evaluate_model_on_classwise_loaders(
    model: nn.Module,
    classwise_loaders: Mapping[int, Iterable],
    criterion: nn.Module,
    device: Union[str, torch.device],
    max_val_batches: Optional[int] = None,
) -> Dict[int, Dict[str, float]]:
    """
    Evaluate one model on multiple classwise loaders.
    """
    out: Dict[int, Dict[str, float]] = {}
    for class_id, loader in classwise_loaders.items():
        out[int(class_id)] = evaluate_model_on_loader(
            model=model,
            data_loader=loader,
            criterion=criterion,
            device=device,
            max_val_batches=max_val_batches,
        )
    return out


# ============================================================
# Coalition value functions
# ============================================================

def value_function_loss_decrease(
    global_model: nn.Module,
    global_state_dict: Mapping[str, torch.Tensor],
    coalition_results: Sequence[ClientResult],
    val_loader: Iterable,
    criterion: nn.Module,
    device: Union[str, torch.device],
    use_sample_weight: bool = False,
    base_loss: Optional[float] = None,
    max_val_batches: Optional[int] = None,
) -> float:
    """
    Coalition value based on validation loss decrease:

        v(S) = loss(global) - loss(coalition_model)

    coalition_model is built by:
        coalition_state = global_state + aggregated_delta
    """
    device = torch.device(device)

    if base_loss is None:
        global_eval_model = clone_model_with_state(global_model, global_state_dict, device=device)
        base_loss = evaluate_loss(
            model=global_eval_model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
            max_val_batches=max_val_batches,
        )

    coalition_state = build_coalition_state(
        global_state_dict=global_state_dict,
        coalition_results=coalition_results,
        use_sample_weight=use_sample_weight,
    )
    coalition_model = clone_model_with_state(global_model, coalition_state, device=device)

    coalition_loss = evaluate_loss(
        model=coalition_model,
        data_loader=val_loader,
        criterion=criterion,
        device=device,
        max_val_batches=max_val_batches,
    )

    return float(base_loss - coalition_loss)


# ============================================================
# Direct classwise contribution
# ============================================================

def compute_classwise_direct_contributions(
    global_model: nn.Module,
    global_state_dict: Mapping[str, torch.Tensor],
    client_results: Sequence[ClientResult],
    classwise_loaders: Mapping[int, Iterable],
    criterion: nn.Module,
    device: Union[str, torch.device],
    metric: str = "loss_reduction",
    max_val_batches: Optional[int] = None,
) -> Dict[int, Dict[int, float]]:
    """
    Compute direct per-class contribution of each selected client.

    For each client i and class c:
        - Build model(global + delta_i)
        - Compare against current global model on D_v^(c)

    metric:
        "loss_reduction" : loss(global, c) - loss(client_i, c)
        "acc_gain"       : acc(client_i, c) - acc(global, c)

    Returns:
        {
            client_id: {
                class_id: score
            }
        }
    """
    metric = metric.lower().strip()
    if metric not in {"loss_reduction", "acc_gain"}:
        raise ValueError(f"Unsupported metric: {metric}")

    device = torch.device(device)

    global_eval_model = clone_model_with_state(global_model, global_state_dict, device=device)
    global_class_metrics = evaluate_model_on_classwise_loaders(
        model=global_eval_model,
        classwise_loaders=classwise_loaders,
        criterion=criterion,
        device=device,
        max_val_batches=max_val_batches,
    )

    out: Dict[int, Dict[int, float]] = {}

    for client_result in client_results:
        cid = extract_client_id(client_result)

        client_state = build_coalition_state(
            global_state_dict=global_state_dict,
            coalition_results=[client_result],
            use_sample_weight=False,
        )
        client_model = clone_model_with_state(global_model, client_state, device=device)

        client_class_metrics = evaluate_model_on_classwise_loaders(
            model=client_model,
            classwise_loaders=classwise_loaders,
            criterion=criterion,
            device=device,
            max_val_batches=max_val_batches,
        )

        class_scores: Dict[int, float] = {}
        for class_id in sorted(classwise_loaders.keys()):
            g_metrics = global_class_metrics[int(class_id)]
            c_metrics = client_class_metrics[int(class_id)]

            if metric == "loss_reduction":
                score = float(g_metrics["loss"] - c_metrics["loss"])
            else:
                score = float(c_metrics["acc"] - g_metrics["acc"])

            class_scores[int(class_id)] = score

        out[int(cid)] = class_scores

    return out


# ============================================================
# Exact Shapley estimation
# ============================================================

def estimate_shapley_values_exact(
    global_model: nn.Module,
    global_state_dict: Mapping[str, torch.Tensor],
    client_results: Sequence[ClientResult],
    val_loader: Iterable,
    criterion: nn.Module,
    device: Union[str, torch.device],
    use_sample_weight: bool = False,
    max_val_batches: Optional[int] = None,
) -> Dict[int, float]:
    """
    Exact Shapley value by enumerating all coalitions.

    Suitable only for a small number of selected clients.
    """
    client_results = list(client_results)
    n = len(client_results)

    if n == 0:
        return {}
    if n == 1:
        cid = extract_client_id(client_results[0])
        v_single = value_function_loss_decrease(
            global_model=global_model,
            global_state_dict=global_state_dict,
            coalition_results=client_results,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            use_sample_weight=use_sample_weight,
            base_loss=None,
            max_val_batches=max_val_batches,
        )
        return {cid: float(v_single)}

    id_map = client_results_to_id_map(client_results)
    client_ids = list(id_map.keys())

    base_model = clone_model_with_state(global_model, global_state_dict, device=device)
    base_loss = evaluate_loss(
        model=base_model,
        data_loader=val_loader,
        criterion=criterion,
        device=device,
        max_val_batches=max_val_batches,
    )

    coalition_value_cache: Dict[Tuple[int, ...], float] = {tuple(): 0.0}

    def v_of(coalition_ids: Sequence[int]) -> float:
        key = tuple(sorted(int(cid) for cid in coalition_ids))
        if key in coalition_value_cache:
            return coalition_value_cache[key]

        coalition_results_local = subset_client_results_by_ids(client_results, key)
        value = value_function_loss_decrease(
            global_model=global_model,
            global_state_dict=global_state_dict,
            coalition_results=coalition_results_local,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            use_sample_weight=use_sample_weight,
            base_loss=base_loss,
            max_val_batches=max_val_batches,
        )
        coalition_value_cache[key] = float(value)
        return float(value)

    shapley: Dict[int, float] = {cid: 0.0 for cid in client_ids}
    n_fact = math.factorial(n)

    for cid in client_ids:
        others = [x for x in client_ids if x != cid]

        for r in range(len(others) + 1):
            for subset in combinations(others, r):
                subset_ids = list(subset)
                subset_with_cid = subset_ids + [cid]

                marginal = v_of(subset_with_cid) - v_of(subset_ids)
                weight = (
                    math.factorial(len(subset_ids))
                    * math.factorial(n - len(subset_ids) - 1)
                    / n_fact
                )
                shapley[cid] += float(weight * marginal)

    return {cid: float(val) for cid, val in shapley.items()}


# ============================================================
# Monte Carlo Shapley estimation
# ============================================================

def estimate_shapley_values_mc(
    global_model: nn.Module,
    global_state_dict: Mapping[str, torch.Tensor],
    client_results: Sequence[ClientResult],
    val_loader: Iterable,
    criterion: nn.Module,
    device: Union[str, torch.device],
    num_mc: int = 30,
    seed: Optional[int] = 42,
    use_sample_weight: bool = False,
    max_val_batches: Optional[int] = None,
    return_debug: bool = False,
) -> Union[Dict[int, float], Tuple[Dict[int, float], Dict[str, Any]]]:
    """
    Monte Carlo Shapley estimation by random permutations.
    """
    client_results = list(client_results)
    n = len(client_results)

    if n == 0:
        empty: Dict[int, float] = {}
        if return_debug:
            return empty, {
                "method": "mc",
                "num_clients": 0,
                "num_mc": 0,
                "use_sample_weight": use_sample_weight,
            }
        return empty

    if num_mc <= 0:
        raise ValueError("num_mc must be positive.")

    rng = random.Random(seed)
    client_ids = extract_client_ids(client_results)

    base_model = clone_model_with_state(global_model, global_state_dict, device=device)
    base_loss = evaluate_loss(
        model=base_model,
        data_loader=val_loader,
        criterion=criterion,
        device=device,
        max_val_batches=max_val_batches,
    )

    value_cache: Dict[Tuple[int, ...], float] = {tuple(): 0.0}
    cache_hits = 0
    cache_misses = 0

    def v_of(coalition_ids: Sequence[int]) -> float:
        nonlocal cache_hits, cache_misses

        key = tuple(sorted(int(cid) for cid in coalition_ids))
        if key in value_cache:
            cache_hits += 1
            return value_cache[key]

        cache_misses += 1
        coalition_results_local = subset_client_results_by_ids(client_results, key)
        value = value_function_loss_decrease(
            global_model=global_model,
            global_state_dict=global_state_dict,
            coalition_results=coalition_results_local,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            use_sample_weight=use_sample_weight,
            base_loss=base_loss,
            max_val_batches=max_val_batches,
        )
        value_cache[key] = float(value)
        return float(value)

    shapley_sum: Dict[int, float] = {cid: 0.0 for cid in client_ids}

    for _ in range(num_mc):
        perm = client_ids[:]
        rng.shuffle(perm)

        prefix_ids: List[int] = []
        prev_value = 0.0

        for cid in perm:
            prefix_with_cid = prefix_ids + [cid]
            new_value = v_of(prefix_with_cid)
            marginal = new_value - prev_value
            shapley_sum[cid] += marginal

            prefix_ids = prefix_with_cid
            prev_value = new_value

    shapley = {
        cid: float(shapley_sum[cid] / float(num_mc))
        for cid in client_ids
    }

    if return_debug:
        full_value = v_of(client_ids)
        debug_info = {
            "method": "mc",
            "num_clients": n,
            "num_mc": int(num_mc),
            "seed": seed,
            "use_sample_weight": bool(use_sample_weight),
            "base_loss": float(base_loss),
            "sum_shapley": float(sum(shapley.values())),
            "full_coalition_value": float(full_value),
            "cache_size": int(len(value_cache)),
            "cache_hits": int(cache_hits),
            "cache_misses": int(cache_misses),
        }
        return shapley, debug_info

    return shapley


# ============================================================
# Unified API
# ============================================================

def estimate_shapley_values(
    global_model: nn.Module,
    global_state_dict: Mapping[str, torch.Tensor],
    client_results: Sequence[ClientResult],
    val_loader: Iterable,
    criterion: nn.Module,
    device: Union[str, torch.device],
    method: str = "mc",
    num_mc: int = 30,
    seed: Optional[int] = 42,
    use_sample_weight: bool = False,
    max_val_batches: Optional[int] = None,
    return_debug: bool = False,
) -> Union[Dict[int, float], Tuple[Dict[int, float], Dict[str, Any]]]:
    """
    Unified Shapley estimator aligned with the current project.
    """
    method = method.lower().strip()

    if method == "exact":
        shapley = estimate_shapley_values_exact(
            global_model=global_model,
            global_state_dict=global_state_dict,
            client_results=client_results,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            use_sample_weight=use_sample_weight,
            max_val_batches=max_val_batches,
        )
        if return_debug:
            debug_info = {
                "method": "exact",
                "num_clients": len(list(client_results)),
                "use_sample_weight": bool(use_sample_weight),
                "sum_shapley": float(sum(shapley.values())),
            }
            return shapley, debug_info
        return shapley

    if method == "mc":
        return estimate_shapley_values_mc(
            global_model=global_model,
            global_state_dict=global_state_dict,
            client_results=client_results,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            num_mc=num_mc,
            seed=seed,
            use_sample_weight=use_sample_weight,
            max_val_batches=max_val_batches,
            return_debug=return_debug,
        )

    raise ValueError(f"Unsupported method: {method}")


# ============================================================
# Classwise Shapley extension
# ============================================================

def estimate_classwise_shapley_values(
    global_model: nn.Module,
    global_state_dict: Mapping[str, torch.Tensor],
    client_results: Sequence[ClientResult],
    classwise_loaders: Mapping[int, Iterable],
    criterion: nn.Module,
    device: Union[str, torch.device],
    method: str = "mc",
    num_mc: int = 30,
    seed: Optional[int] = 42,
    use_sample_weight: bool = False,
    max_val_batches: Optional[int] = None,
    return_debug: bool = False,
) -> Union[
    Dict[int, Dict[int, float]],
    Tuple[Dict[int, Dict[int, float]], Dict[int, Dict[str, Any]]]
]:
    """
    Estimate per-class Shapley value.

    Returns:
        {
            client_id: {
                class_id: shapley_value
            }
        }

    If return_debug=True:
        (
            classwise_shapley_dict,
            debug_by_class
        )
    """
    client_ids = extract_client_ids(client_results)
    class_ids = sorted(int(c) for c in classwise_loaders.keys())

    out: Dict[int, Dict[int, float]] = {
        int(cid): {} for cid in client_ids
    }
    debug_by_class: Dict[int, Dict[str, Any]] = {}

    for class_id in class_ids:
        loader = classwise_loaders[int(class_id)]

        class_seed = None if seed is None else int(seed + int(class_id))

        shapley_out = estimate_shapley_values(
            global_model=global_model,
            global_state_dict=global_state_dict,
            client_results=client_results,
            val_loader=loader,
            criterion=criterion,
            device=device,
            method=method,
            num_mc=num_mc,
            seed=class_seed,
            use_sample_weight=use_sample_weight,
            max_val_batches=max_val_batches,
            return_debug=return_debug,
        )

        if return_debug:
            shapley_dict_c, debug_info_c = shapley_out
            debug_by_class[int(class_id)] = debug_info_c
        else:
            shapley_dict_c = shapley_out

        for cid, value in shapley_dict_c.items():
            out[int(cid)][int(class_id)] = float(value)

    if return_debug:
        return out, debug_by_class
    return out


# ============================================================
# Classwise summary helpers
# ============================================================

def summarize_classwise_contributions(
    class_contrib_dict: Mapping[int, float],
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """
    Summarize one client's classwise contribution vector.

    Output fields are designed for later logging / detector building.
    """
    if len(class_contrib_dict) == 0:
        return {
            "vector": [],
            "main_class": -1,
            "max_score": 0.0,
            "min_score": 0.0,
            "sum_positive": 0.0,
            "sum_negative": 0.0,
            "positive_peak_ratio": 0.0,
            "variance": 0.0,
            "num_positive_classes": 0,
        }

    class_ids = sorted(int(c) for c in class_contrib_dict.keys())
    vector = [float(class_contrib_dict[c]) for c in class_ids]

    max_score = float(max(vector))
    min_score = float(min(vector))

    positive_vals = [max(v, 0.0) for v in vector]
    negative_vals = [min(v, 0.0) for v in vector]

    sum_positive = float(sum(positive_vals))
    sum_negative = float(sum(negative_vals))
    num_positive_classes = int(sum(1 for v in vector if v > 0.0))

    if len(vector) == 1:
        variance = 0.0
    else:
        mean_v = float(sum(vector) / len(vector))
        variance = float(sum((v - mean_v) ** 2 for v in vector) / len(vector))

    if sum_positive > eps:
        max_pos = float(max(positive_vals))
        positive_peak_ratio = float(max_pos / (sum_positive + eps))
        main_class = int(class_ids[positive_vals.index(max_pos)])
    else:
        positive_peak_ratio = 0.0
        main_class = int(class_ids[vector.index(max_score)])

    return {
        "vector": vector,
        "main_class": int(main_class),
        "max_score": float(max_score),
        "min_score": float(min_score),
        "sum_positive": float(sum_positive),
        "sum_negative": float(sum_negative),
        "positive_peak_ratio": float(positive_peak_ratio),
        "variance": float(variance),
        "num_positive_classes": int(num_positive_classes),
    }


def summarize_client_classwise_contributions(
    classwise_dict: Mapping[int, Mapping[int, float]],
    eps: float = 1e-12,
) -> Dict[int, Dict[str, Any]]:
    """
    Apply summarize_classwise_contributions to all clients.
    """
    out: Dict[int, Dict[str, Any]] = {}
    for cid, class_dict in classwise_dict.items():
        out[int(cid)] = summarize_classwise_contributions(class_dict, eps=eps)
    return out


# ============================================================
# Extra helpers for logging / debugging
# ============================================================

def summarize_shapley_values(shapley_dict: Mapping[int, float]) -> Dict[str, float]:
    """
    Summarize a shapley-value dictionary.
    """
    if len(shapley_dict) == 0:
        return {
            "count": 0.0,
            "mean": 0.0,
            "min": 0.0,
            "max": 0.0,
            "sum": 0.0,
        }

    values = list(shapley_dict.values())
    return {
        "count": float(len(values)),
        "mean": float(sum(values) / len(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "sum": float(sum(values)),
    }


def sort_shapley_values(
    shapley_dict: Mapping[int, float],
    descending: bool = True,
) -> List[Tuple[int, float]]:
    """
    Return shapley items sorted by value.
    """
    items = list(shapley_dict.items())
    items.sort(key=lambda x: x[1], reverse=descending)
    return items


def coalition_value_of_all_clients(
    global_model: nn.Module,
    global_state_dict: Mapping[str, torch.Tensor],
    client_results: Sequence[ClientResult],
    val_loader: Iterable,
    criterion: nn.Module,
    device: Union[str, torch.device],
    use_sample_weight: bool = False,
    max_val_batches: Optional[int] = None,
) -> float:
    """
    Convenience helper: value of the full selected-client coalition.
    """
    return value_function_loss_decrease(
        global_model=global_model,
        global_state_dict=global_state_dict,
        coalition_results=client_results,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        use_sample_weight=use_sample_weight,
        base_loss=None,
        max_val_batches=max_val_batches,
    )