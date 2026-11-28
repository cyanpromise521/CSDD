# attacks/afr.py
# -*- coding: utf-8 -*-

"""
Paper-faithful AFR attack module.

This version is designed to be a drop-in replacement for the current project.

Project convention:
    delta_state_dict = local_state_dict - global_state_dict

Paper-faithful AFR:
    1) Build strict SDFR scaled delta
         g'_t = ( ||w_g^t - w_g^{t-1}|| / ||w_g^{t-1} - w_g^{t-2}|| ) * (w_g^t - w_g^{t-1})

    2) Build Gaussian noise on randomly chosen parameters
         phi_t = sqrt( n^2 / ( n + (n^2 - n) E(cos beta) ) - 1 ) * E(g') * N(0, 1/d)

    3) Add the noise to the randomly chosen parameters in g'

Notes:
    - The paper text available in the provided PDF is formula-parsed imperfectly,
      but this implementation follows the standard reading of the AFR equation.
    - E(g') is implemented as a scalar estimator of the strict SDFR delta magnitude.
      Default: mean absolute value of flattened g'.

Implementation notes for current project:
    1. keep the current server-facing API:
           attack(context) / apply_attack(context) / apply_afr(context)
    2. keep one attacker object per malicious client_id
    3. use shared module-level global-model history, because AFR depends on
       the server global trajectory through SDFR
    4. keep some legacy config keys in the signature for compatibility, but
       do not use them in the strict paper-faithful AFR core
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import torch


# ============================================================
# Basic state_dict helpers
# ============================================================

def clone_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Deep clone state_dict to CPU tensors.
    """
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def zeros_like_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Build a zero state_dict with the same keys / shapes / dtypes.
    """
    return {k: torch.zeros_like(v).cpu() for k, v in state_dict.items()}


def add_state_dicts(
    a: Dict[str, torch.Tensor],
    b: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    a + b
    """
    out = {}
    for k in a.keys():
        if a[k].dtype.is_floating_point:
            out[k] = a[k] + b[k].to(a[k].dtype)
        else:
            out[k] = a[k] + b[k].to(a[k].dtype)
    return out


def sub_state_dicts(
    a: Dict[str, torch.Tensor],
    b: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    a - b
    """
    out = {}
    for k in a.keys():
        if a[k].dtype.is_floating_point:
            out[k] = a[k] - b[k].to(a[k].dtype)
        else:
            out[k] = a[k] - b[k].to(a[k].dtype)
    return out


def scale_state_dict(
    state_dict: Dict[str, torch.Tensor],
    scalar: float,
) -> Dict[str, torch.Tensor]:
    """
    scalar * state_dict

    For non-floating tensors, keep zeros to avoid dtype issues.
    In this project AFR should only affect floating tensors anyway.
    """
    scalar = float(scalar)
    out = {}
    for k, v in state_dict.items():
        if v.dtype.is_floating_point:
            out[k] = v * scalar
        else:
            out[k] = torch.zeros_like(v).cpu()
    return out


def flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Flatten a state_dict / delta_state_dict into one float vector.
    """
    if len(state_dict) == 0:
        return torch.tensor([], dtype=torch.float32)

    chunks = []
    for v in state_dict.values():
        chunks.append(v.detach().cpu().reshape(-1).float())
    return torch.cat(chunks, dim=0)


def restore_state_shapes(
    flat_tensor: torch.Tensor,
    template_state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Restore a flat float tensor to the structure of template_state_dict.

    Non-floating tensors are kept at zero.
    """
    out = {}
    pointer = 0
    for k, v in template_state_dict.items():
        numel = v.numel()
        piece = flat_tensor[pointer:pointer + numel]
        pointer += numel

        if v.dtype.is_floating_point:
            out[k] = piece.view_as(v).to(v.dtype).clone().cpu()
        else:
            out[k] = torch.zeros_like(v).cpu()
    return out


def l2_norm_state_dict(state_dict: Dict[str, torch.Tensor]) -> float:
    """
    L2 norm of a state_dict / delta_state_dict.
    """
    flat = flatten_state_dict(state_dict)
    if flat.numel() == 0:
        return 0.0
    return float(torch.norm(flat, p=2).item())


def linf_norm_state_dict(state_dict: Dict[str, torch.Tensor]) -> float:
    """
    Linf norm of a state_dict / delta_state_dict.
    """
    flat = flatten_state_dict(state_dict)
    if flat.numel() == 0:
        return 0.0
    return float(torch.norm(flat, p=float("inf")).item())


def clip_state_dict_l2_norm(
    state_dict: Dict[str, torch.Tensor],
    max_norm: float,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """
    Clip a delta_state_dict by global L2 norm.
    """
    current_norm = l2_norm_state_dict(state_dict)
    if current_norm <= max_norm + eps:
        return clone_state_dict(state_dict)

    scale = float(max_norm) / (current_norm + eps)
    return scale_state_dict(state_dict, scale)


# ============================================================
# Shared module-level global history
# ============================================================

_AFR_SHARED_STATE: Dict[str, Any] = {
    # list of tuples: (round_idx_or_none, global_state_dict)
    "global_history": [],
    "last_observed_round": None,
}


def _reset_shared_state() -> None:
    _AFR_SHARED_STATE["global_history"] = []
    _AFR_SHARED_STATE["last_observed_round"] = None


def _get_history_length() -> int:
    return len(_AFR_SHARED_STATE["global_history"])


def _append_global_state_to_history(
    global_state_dict: Dict[str, torch.Tensor],
    round_idx: Optional[int] = None,
    keep_last_k: int = 3,
) -> None:
    history: List[Tuple[Optional[int], Dict[str, torch.Tensor]]] = _AFR_SHARED_STATE["global_history"]
    history.append((None if round_idx is None else int(round_idx), clone_state_dict(global_state_dict)))

    if len(history) > keep_last_k:
        del history[:-keep_last_k]


def _observe_global_state_once_per_round(
    global_state_dict: Dict[str, torch.Tensor],
    round_idx: Optional[int] = None,
) -> None:
    """
    Observe current global state only once per round, so multiple malicious
    clients selected in the same round do not duplicate history entries.
    """
    current_round = None if round_idx is None else int(round_idx)
    last_round = _AFR_SHARED_STATE["last_observed_round"]

    if current_round is not None:
        if last_round == current_round:
            return
        _append_global_state_to_history(global_state_dict, round_idx=current_round, keep_last_k=3)
        _AFR_SHARED_STATE["last_observed_round"] = current_round
        return

    history: List[Tuple[Optional[int], Dict[str, torch.Tensor]]] = _AFR_SHARED_STATE["global_history"]
    if len(history) > 0:
        _, last_state = history[-1]
        same = True
        for k in global_state_dict.keys():
            if not torch.equal(global_state_dict[k].cpu(), last_state[k].cpu()):
                same = False
                break
        if same:
            return

    _append_global_state_to_history(global_state_dict, round_idx=None, keep_last_k=3)
    _AFR_SHARED_STATE["last_observed_round"] = None


def _get_last_three_globals() -> Optional[
    Tuple[
        Dict[str, torch.Tensor],
        Dict[str, torch.Tensor],
        Dict[str, torch.Tensor],
    ]
]:
    """
    Return (w_{t-2}, w_{t-1}, w_t) if available, else None.
    """
    history: List[Tuple[Optional[int], Dict[str, torch.Tensor]]] = _AFR_SHARED_STATE["global_history"]
    if len(history) < 3:
        return None

    w_t_minus_2 = clone_state_dict(history[-3][1])
    w_t_minus_1 = clone_state_dict(history[-2][1])
    w_t = clone_state_dict(history[-1][1])
    return w_t_minus_2, w_t_minus_1, w_t


# ============================================================
# AFR helpers
# ============================================================

def _compute_strict_sdfr_delta_from_history(
    eps: float = 1e-12,
    max_scale_ratio: Optional[float] = None,
) -> Tuple[Optional[Dict[str, torch.Tensor]], Optional[float], Optional[float], Optional[float], bool]:
    """
    Compute strict SDFR delta from the shared last-three-global history.

    Returns:
        (g_prime, ratio, curr_norm, prev_norm, formula_ready)
    """
    triple = _get_last_three_globals()
    if triple is None:
        return None, None, None, None, False

    w_t_minus_2, w_t_minus_1, w_t = triple

    prev_drift = sub_state_dicts(w_t_minus_1, w_t_minus_2)
    curr_drift = sub_state_dicts(w_t, w_t_minus_1)

    prev_norm = l2_norm_state_dict(prev_drift)
    curr_norm = l2_norm_state_dict(curr_drift)

    if prev_norm <= eps:
        return zeros_like_state_dict(curr_drift), 0.0, curr_norm, prev_norm, False

    ratio = curr_norm / (prev_norm + eps)
    if max_scale_ratio is not None:
        ratio = min(ratio, float(max_scale_ratio))

    g_prime = scale_state_dict(curr_drift, ratio)
    return g_prime, float(ratio), float(curr_norm), float(prev_norm), True


def _estimate_E_gprime(
    g_prime: Dict[str, torch.Tensor],
    mode: str = "mean_abs",
    eps: float = 1e-12,
) -> float:
    """
    Estimate scalar E(g') from strict SDFR delta.

    Supported modes:
        - "mean_abs": mean absolute value of flattened g'
        - "rms":      root mean square magnitude of flattened g'
        - "mean":     signed mean of flattened g'
    """
    flat = flatten_state_dict(g_prime)
    if flat.numel() == 0:
        return float(eps)

    mode = str(mode).lower().strip()
    if mode == "mean_abs":
        val = float(flat.abs().mean().item())
    elif mode == "rms":
        val = float(torch.sqrt(torch.mean(flat ** 2)).item())
    elif mode == "mean":
        val = float(flat.mean().item())
    else:
        raise ValueError(f"Unsupported egprime_estimator mode: {mode}")

    return max(abs(val), float(eps))


def _resolve_selected_param_count(
    total_numel: int,
    selected_param_count: Optional[int] = None,
    selected_param_fraction: float = 0.1,
) -> int:
    """
    Resolve the number d of randomly chosen parameters.
    """
    if total_numel <= 0:
        return 0

    if selected_param_count is not None:
        d = int(selected_param_count)
    else:
        frac = float(selected_param_fraction)
        frac = min(max(frac, 0.0), 1.0)
        d = int(math.ceil(total_numel * frac))

    d = max(1, min(d, total_numel))
    return d


def _build_random_subset_noise(
    template_delta: Dict[str, torch.Tensor],
    d: int,
    scalar_multiplier: float,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """
    Build sparse Gaussian noise on randomly chosen coordinates only.

    Each selected coordinate is sampled from:
        N(0, 1/d)  => std = sqrt(1/d)

    Then the whole selected noise vector is multiplied by scalar_multiplier.
    """
    flat_template = flatten_state_dict(template_delta)
    total_numel = int(flat_template.numel())

    if total_numel == 0 or d <= 0 or scalar_multiplier == 0.0:
        return zeros_like_state_dict(template_delta)

    d = min(int(d), total_numel)

    noise_flat = torch.zeros(total_numel, dtype=torch.float32)
    perm = torch.randperm(total_numel, generator=generator)
    chosen = perm[:d]

    std = math.sqrt(1.0 / float(d))
    sampled = torch.randn(d, generator=generator, dtype=torch.float32) * std
    noise_flat[chosen] = sampled * float(scalar_multiplier)

    return restore_state_shapes(noise_flat, template_delta)


# ============================================================
# AFR Attack
# ============================================================

class AFRAttack:
    """
    Paper-faithful AFR attacker.

    Core formula:
        1) strict SDFR:
             g'_t = (||w_t - w_{t-1}|| / ||w_{t-1} - w_{t-2}||) * (w_t - w_{t-1})

        2) strict AFR noise:
             noise_t = sqrt( n^2 / ( n + (n^2 - n) E(cos beta) ) - 1 ) * E(g') * N(0, 1/d)

        3) add the noise only to randomly chosen parameters in g'
    """

    def __init__(
        self,
        num_clients: Optional[int] = None,
        expected_cos_beta: float = 0.0,
        selected_param_count: Optional[int] = None,
        selected_param_fraction: float = 0.1,
        egprime_estimator: str = "mean_abs",
        clip_l2_norm: Optional[float] = None,
        eps: float = 1e-12,
        warmup_strategy: str = "zero",
        max_scale_ratio: Optional[float] = None,
        seed: int = 42,

        # legacy compatibility only:
        drift_weight: float = 1.0,
        prev_fake_weight: float = 0.5,
        ref_benign_weight: float = 1.0,
        noise_std: float = 0.0,
        keep_prob: float = 1.0,
        target_norm_mode: str = "history_mean",
        fixed_target_norm: Optional[float] = None,
        norm_ema_alpha: float = 0.3,
        use_global_drift: bool = True,
    ):
        self.num_clients = None if num_clients is None else int(num_clients)
        self.expected_cos_beta = float(expected_cos_beta)
        self.selected_param_count = selected_param_count
        self.selected_param_fraction = float(selected_param_fraction)
        self.egprime_estimator = str(egprime_estimator).lower().strip()
        self.clip_l2_norm = clip_l2_norm
        self.eps = float(eps)
        self.warmup_strategy = str(warmup_strategy).lower().strip()
        self.max_scale_ratio = None if max_scale_ratio is None else float(max_scale_ratio)
        self.seed = int(seed)

        # legacy fields kept only for compatibility / transparency
        self.drift_weight = float(drift_weight)
        self.prev_fake_weight = float(prev_fake_weight)
        self.ref_benign_weight = float(ref_benign_weight)
        self.noise_std = float(noise_std)
        self.keep_prob = float(keep_prob)
        self.target_norm_mode = str(target_norm_mode).lower().strip()
        self.fixed_target_norm = fixed_target_norm
        self.norm_ema_alpha = float(norm_ema_alpha)
        self.use_global_drift = bool(use_global_drift)

        self.rng = torch.Generator()
        self.rng.manual_seed(self.seed)

        # debug cache
        self.last_formula_ready: bool = False
        self.last_sdfr_ratio: Optional[float] = None
        self.last_curr_drift_norm: Optional[float] = None
        self.last_prev_drift_norm: Optional[float] = None
        self.last_num_clients: Optional[int] = None
        self.last_selected_param_count: Optional[int] = None
        self.last_expected_cos_beta: Optional[float] = None
        self.last_e_gprime: Optional[float] = None
        self.last_noise_multiplier: Optional[float] = None
        self.last_noise_l2: Optional[float] = None
        self.last_gprime_l2: Optional[float] = None

    # --------------------------------------------------------
    # state
    # --------------------------------------------------------
    def reset(self) -> None:
        self.rng = torch.Generator()
        self.rng.manual_seed(self.seed)

        self.last_formula_ready = False
        self.last_sdfr_ratio = None
        self.last_curr_drift_norm = None
        self.last_prev_drift_norm = None
        self.last_num_clients = None
        self.last_selected_param_count = None
        self.last_expected_cos_beta = None
        self.last_e_gprime = None
        self.last_noise_multiplier = None
        self.last_noise_l2 = None
        self.last_gprime_l2 = None

    # --------------------------------------------------------
    # shared observation
    # --------------------------------------------------------
    def observe_global_state(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
    ) -> None:
        _observe_global_state_once_per_round(
            global_state_dict=global_state_dict,
            round_idx=round_idx,
        )

    # --------------------------------------------------------
    # helper
    # --------------------------------------------------------
    def _resolve_num_clients(
        self,
        num_clients_override: Optional[int] = None,
    ) -> int:
        if num_clients_override is not None:
            return max(1, int(num_clients_override))
        if self.num_clients is not None:
            return max(1, int(self.num_clients))
        return 1

    def _compute_noise_multiplier(
        self,
        n_clients: int,
        expected_cos_beta: float,
        e_gprime: float,
    ) -> float:
        """
        Compute the scalar part of AFR noise:
            sqrt( n^2 / ( n + (n^2 - n) E(cos beta) ) - 1 ) * E(g')
        """
        n = float(max(1, int(n_clients)))
        ecb = float(expected_cos_beta)

        denom = n + (n * n - n) * ecb
        denom = max(denom, self.eps)

        inner = (n * n) / denom - 1.0
        inner = max(inner, 0.0)

        return float(math.sqrt(inner) * float(e_gprime))

    def _warmup_delta(
        self,
        global_state_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Resolve what to do before three global snapshots are available.

        Strict default:
            - return zero delta
        """
        current_global = clone_state_dict(global_state_dict)

        if self.warmup_strategy == "zero":
            return zeros_like_state_dict(current_global)

        raise ValueError(
            f"Unsupported warmup_strategy: {self.warmup_strategy}. "
            f"Expected 'zero'."
        )

    # --------------------------------------------------------
    # forge
    # --------------------------------------------------------
    def craft_delta(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
        num_clients_override: Optional[int] = None,
        expected_cos_beta_override: Optional[float] = None,
        reference_delta: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Craft a forged local delta following the paper AFR formula.

        reference_delta is ignored and kept only for compatibility with the
        current project / previous AFR implementation.
        """
        _ = reference_delta

        self.observe_global_state(
            global_state_dict=global_state_dict,
            round_idx=round_idx,
        )

        g_prime, ratio, curr_norm, prev_norm, formula_ready = _compute_strict_sdfr_delta_from_history(
            eps=self.eps,
            max_scale_ratio=self.max_scale_ratio,
        )

        self.last_formula_ready = bool(formula_ready)
        self.last_sdfr_ratio = ratio
        self.last_curr_drift_norm = curr_norm
        self.last_prev_drift_norm = prev_norm

        if g_prime is None or not formula_ready:
            forged_delta = self._warmup_delta(global_state_dict)
            if self.clip_l2_norm is not None:
                forged_delta = clip_state_dict_l2_norm(
                    forged_delta,
                    max_norm=float(self.clip_l2_norm),
                    eps=self.eps,
                )
            self.last_gprime_l2 = 0.0
            self.last_noise_l2 = 0.0
            self.last_e_gprime = None
            self.last_noise_multiplier = None
            self.last_selected_param_count = None
            self.last_num_clients = None
            self.last_expected_cos_beta = None
            return forged_delta

        # strict SDFR base
        self.last_gprime_l2 = l2_norm_state_dict(g_prime)

        # resolve AFR parameters
        n_clients = self._resolve_num_clients(num_clients_override=num_clients_override)
        expected_cos_beta = (
            self.expected_cos_beta
            if expected_cos_beta_override is None
            else float(expected_cos_beta_override)
        )

        e_gprime = _estimate_E_gprime(
            g_prime,
            mode=self.egprime_estimator,
            eps=self.eps,
        )

        flat_gprime = flatten_state_dict(g_prime)
        total_numel = int(flat_gprime.numel())
        d = _resolve_selected_param_count(
            total_numel=total_numel,
            selected_param_count=self.selected_param_count,
            selected_param_fraction=self.selected_param_fraction,
        )

        noise_multiplier = self._compute_noise_multiplier(
            n_clients=n_clients,
            expected_cos_beta=expected_cos_beta,
            e_gprime=e_gprime,
        )

        noise_state = _build_random_subset_noise(
            template_delta=g_prime,
            d=d,
            scalar_multiplier=noise_multiplier,
            generator=self.rng,
        )

        forged_delta = add_state_dicts(g_prime, noise_state)

        if self.clip_l2_norm is not None:
            forged_delta = clip_state_dict_l2_norm(
                forged_delta,
                max_norm=float(self.clip_l2_norm),
                eps=self.eps,
            )

        self.last_num_clients = int(n_clients)
        self.last_selected_param_count = int(d)
        self.last_expected_cos_beta = float(expected_cos_beta)
        self.last_e_gprime = float(e_gprime)
        self.last_noise_multiplier = float(noise_multiplier)
        self.last_noise_l2 = float(l2_norm_state_dict(noise_state))

        return forged_delta

    def craft_state(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
        num_clients_override: Optional[int] = None,
        expected_cos_beta_override: Optional[float] = None,
        reference_delta: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Craft a forged uploaded full model state.

        Returns:
            forged_state = global_state + forged_delta
        """
        current_global = clone_state_dict(global_state_dict)
        forged_delta = self.craft_delta(
            global_state_dict=current_global,
            round_idx=round_idx,
            num_clients_override=num_clients_override,
            expected_cos_beta_override=expected_cos_beta_override,
            reference_delta=reference_delta,
        )
        forged_state = add_state_dicts(current_global, forged_delta)
        return forged_state

    # --------------------------------------------------------
    # helper for client-result style interface
    # --------------------------------------------------------
    def attack_client_result(
        self,
        client_result: Dict[str, Any],
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
        num_clients_override: Optional[int] = None,
        expected_cos_beta_override: Optional[float] = None,
        reference_delta: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        attacked_result = copy.deepcopy(client_result)

        forged_delta = self.craft_delta(
            global_state_dict=global_state_dict,
            round_idx=round_idx,
            num_clients_override=num_clients_override,
            expected_cos_beta_override=expected_cos_beta_override,
            reference_delta=reference_delta,
        )
        forged_state = add_state_dicts(clone_state_dict(global_state_dict), forged_delta)

        attacked_result["round_idx"] = round_idx
        attacked_result["is_malicious"] = True
        attacked_result["attack_name"] = "afr"
        attacked_result["updated_state_dict"] = forged_state
        attacked_result["delta_state_dict"] = forged_delta

        metrics = attacked_result.get("metrics", {})
        metrics["delta_l2_norm"] = l2_norm_state_dict(forged_delta)
        metrics["delta_linf_norm"] = linf_norm_state_dict(forged_delta)
        attacked_result["metrics"] = metrics

        metadata = attacked_result.get("metadata", {})
        metadata["afr_formula_ready"] = self.last_formula_ready
        metadata["afr_sdfr_ratio"] = self.last_sdfr_ratio
        metadata["afr_curr_drift_norm"] = self.last_curr_drift_norm
        metadata["afr_prev_drift_norm"] = self.last_prev_drift_norm
        metadata["afr_num_clients"] = self.last_num_clients
        metadata["afr_selected_param_count"] = self.last_selected_param_count
        metadata["afr_expected_cos_beta"] = self.last_expected_cos_beta
        metadata["afr_e_gprime"] = self.last_e_gprime
        metadata["afr_noise_multiplier"] = self.last_noise_multiplier
        metadata["afr_noise_l2"] = self.last_noise_l2
        metadata["afr_gprime_l2"] = self.last_gprime_l2
        attacked_result["metadata"] = metadata

        return attacked_result


# ============================================================
# Functional APIs
# ============================================================

def afr_attack_delta(
    current_global_state_dict: Dict[str, torch.Tensor],
    previous_global_state_dict: Dict[str, torch.Tensor],
    previous_previous_global_state_dict: Dict[str, torch.Tensor],
    num_clients: int,
    expected_cos_beta: float = 0.0,
    selected_param_count: Optional[int] = None,
    selected_param_fraction: float = 0.1,
    egprime_estimator: str = "mean_abs",
    clip_l2_norm: Optional[float] = None,
    eps: float = 1e-12,
    max_scale_ratio: Optional[float] = None,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    One-shot AFR forged delta from three consecutive global states.

    Pipeline:
        1) strict SDFR delta g'
        2) sparse Gaussian noise on randomly chosen coordinates
        3) g_afr = g' + noise
    """
    w_t = clone_state_dict(current_global_state_dict)
    w_t_minus_1 = clone_state_dict(previous_global_state_dict)
    w_t_minus_2 = clone_state_dict(previous_previous_global_state_dict)

    curr_drift = sub_state_dicts(w_t, w_t_minus_1)
    prev_drift = sub_state_dicts(w_t_minus_1, w_t_minus_2)

    prev_norm = l2_norm_state_dict(prev_drift)
    curr_norm = l2_norm_state_dict(curr_drift)

    if prev_norm <= eps:
        forged_delta = zeros_like_state_dict(curr_drift)
    else:
        ratio = curr_norm / (prev_norm + eps)
        if max_scale_ratio is not None:
            ratio = min(ratio, float(max_scale_ratio))

        g_prime = scale_state_dict(curr_drift, ratio)

        e_gprime = _estimate_E_gprime(
            g_prime,
            mode=egprime_estimator,
            eps=eps,
        )

        total_numel = int(flatten_state_dict(g_prime).numel())
        d = _resolve_selected_param_count(
            total_numel=total_numel,
            selected_param_count=selected_param_count,
            selected_param_fraction=selected_param_fraction,
        )

        n = float(max(1, int(num_clients)))
        denom = max(n + (n * n - n) * float(expected_cos_beta), eps)
        inner = max((n * n) / denom - 1.0, 0.0)
        noise_multiplier = math.sqrt(inner) * float(e_gprime)

        rng = torch.Generator()
        rng.manual_seed(int(seed))
        noise_state = _build_random_subset_noise(
            template_delta=g_prime,
            d=d,
            scalar_multiplier=noise_multiplier,
            generator=rng,
        )
        forged_delta = add_state_dicts(g_prime, noise_state)

    if clip_l2_norm is not None:
        forged_delta = clip_state_dict_l2_norm(
            forged_delta,
            max_norm=float(clip_l2_norm),
            eps=float(eps),
        )

    return forged_delta


def afr_attack_state(
    current_global_state_dict: Dict[str, torch.Tensor],
    previous_global_state_dict: Dict[str, torch.Tensor],
    previous_previous_global_state_dict: Dict[str, torch.Tensor],
    num_clients: int,
    expected_cos_beta: float = 0.0,
    selected_param_count: Optional[int] = None,
    selected_param_fraction: float = 0.1,
    egprime_estimator: str = "mean_abs",
    clip_l2_norm: Optional[float] = None,
    eps: float = 1e-12,
    max_scale_ratio: Optional[float] = None,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    forged_delta = afr_attack_delta(
        current_global_state_dict=current_global_state_dict,
        previous_global_state_dict=previous_global_state_dict,
        previous_previous_global_state_dict=previous_previous_global_state_dict,
        num_clients=num_clients,
        expected_cos_beta=expected_cos_beta,
        selected_param_count=selected_param_count,
        selected_param_fraction=selected_param_fraction,
        egprime_estimator=egprime_estimator,
        clip_l2_norm=clip_l2_norm,
        eps=eps,
        max_scale_ratio=max_scale_ratio,
        seed=seed,
    )
    return add_state_dicts(clone_state_dict(current_global_state_dict), forged_delta)


def build_afr_attack(
    num_clients: Optional[int] = None,
    expected_cos_beta: float = 0.0,
    selected_param_count: Optional[int] = None,
    selected_param_fraction: float = 0.1,
    egprime_estimator: str = "mean_abs",
    clip_l2_norm: Optional[float] = None,
    eps: float = 1e-12,
    warmup_strategy: str = "zero",
    max_scale_ratio: Optional[float] = None,
    seed: int = 42,

    # legacy compatibility only:
    drift_weight: float = 1.0,
    prev_fake_weight: float = 0.5,
    ref_benign_weight: float = 1.0,
    noise_std: float = 0.0,
    keep_prob: float = 1.0,
    target_norm_mode: str = "history_mean",
    fixed_target_norm: Optional[float] = None,
    norm_ema_alpha: float = 0.3,
    use_global_drift: bool = True,
) -> AFRAttack:
    return AFRAttack(
        num_clients=num_clients,
        expected_cos_beta=expected_cos_beta,
        selected_param_count=selected_param_count,
        selected_param_fraction=selected_param_fraction,
        egprime_estimator=egprime_estimator,
        clip_l2_norm=clip_l2_norm,
        eps=eps,
        warmup_strategy=warmup_strategy,
        max_scale_ratio=max_scale_ratio,
        seed=seed,

        # legacy compatibility only
        drift_weight=drift_weight,
        prev_fake_weight=prev_fake_weight,
        ref_benign_weight=ref_benign_weight,
        noise_std=noise_std,
        keep_prob=keep_prob,
        target_norm_mode=target_norm_mode,
        fixed_target_norm=fixed_target_norm,
        norm_ema_alpha=norm_ema_alpha,
        use_global_drift=use_global_drift,
    )


# ============================================================
# Standard entrypoints for current fl/server.py
# ============================================================

_AFR_ATTACKERS: Dict[int, AFRAttack] = {}


def _get_or_create_attacker(
    client_id: int,
    attack_params: Optional[Dict[str, Any]] = None,
) -> AFRAttack:
    attack_params = attack_params or {}

    if client_id not in _AFR_ATTACKERS:
        # aliases for compatibility
        num_clients = attack_params.get("num_clients", attack_params.get("n_clients", None))
        selected_param_count = attack_params.get("selected_param_count", attack_params.get("d", None))
        selected_param_fraction = attack_params.get("selected_param_fraction", attack_params.get("selected_fraction", 0.1))

        _AFR_ATTACKERS[client_id] = AFRAttack(
            num_clients=None if num_clients is None else int(num_clients),
            expected_cos_beta=float(attack_params.get("expected_cos_beta", 0.0)),
            selected_param_count=None if selected_param_count is None else int(selected_param_count),
            selected_param_fraction=float(selected_param_fraction),
            egprime_estimator=str(attack_params.get("egprime_estimator", "mean_abs")),
            clip_l2_norm=attack_params.get("clip_l2_norm", None),
            eps=float(attack_params.get("eps", 1e-12)),
            warmup_strategy=str(attack_params.get("warmup_strategy", "zero")),
            max_scale_ratio=attack_params.get("max_scale_ratio", None),
            seed=int(attack_params.get("seed", 42 + client_id)),

            # legacy compatibility only
            drift_weight=float(attack_params.get("drift_weight", 1.0)),
            prev_fake_weight=float(attack_params.get("prev_fake_weight", 0.5)),
            ref_benign_weight=float(attack_params.get("ref_benign_weight", 1.0)),
            noise_std=float(attack_params.get("noise_std", 0.0)),
            keep_prob=float(attack_params.get("keep_prob", 1.0)),
            target_norm_mode=str(attack_params.get("target_norm_mode", "history_mean")).lower(),
            fixed_target_norm=attack_params.get("fixed_target_norm", None),
            norm_ema_alpha=float(attack_params.get("norm_ema_alpha", 0.3)),
            use_global_drift=bool(attack_params.get("use_global_drift", True)),
        )

    return _AFR_ATTACKERS[client_id]


def reset_attackers() -> None:
    """
    Clear cached AFR attackers and shared history.
    Useful if you rerun many experiments in the same Python process.
    """
    _AFR_ATTACKERS.clear()
    _reset_shared_state()


def attack(context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Standard server-facing attack entry for current project.

    Expected context keys:
        - client_result
        - global_state_dict
        - round_idx
        - attack_params

    Optional context keys:
        - all_client_results
        - benign_results
        - malicious_results

    Returns:
        {
            "delta_state_dict": attacked_delta,
            "attack_info": {...}
        }
    """
    client_result = context["client_result"]
    global_state_dict = context["global_state_dict"]
    round_idx = context.get("round_idx", None)
    attack_params = context.get("attack_params", {}) or {}

    all_client_results = context.get("all_client_results", None)
    benign_results = context.get("benign_results", [])
    malicious_results = context.get("malicious_results", [])

    client_id = int(client_result["client_id"])
    honest_delta = clone_state_dict(client_result.get("trained_delta_state_dict", {}))

    attacker = _get_or_create_attacker(
        client_id=client_id,
        attack_params=attack_params,
    )

    # Paper-faithful AFR does NOT use benign reference deltas.
    # We keep these for compatibility / transparency only.
    use_reference_delta = bool(attack_params.get("use_reference_delta", False))
    reference_delta = honest_delta if use_reference_delta else None

    # Prefer explicit num_clients in attack_params.
    # Fallback: infer from current selected client results if available.
    if attack_params.get("num_clients", None) is not None:
        num_clients_override = int(attack_params["num_clients"])
    elif attack_params.get("n_clients", None) is not None:
        num_clients_override = int(attack_params["n_clients"])
    elif all_client_results is not None and len(all_client_results) > 0:
        num_clients_override = int(len(all_client_results))
    elif len(benign_results) + len(malicious_results) > 0:
        num_clients_override = int(len(benign_results) + len(malicious_results))
    else:
        num_clients_override = None

    expected_cos_beta_override = attack_params.get("expected_cos_beta", None)

    before_history_len = _get_history_length()

    attacked_delta = attacker.craft_delta(
        global_state_dict=global_state_dict,
        round_idx=round_idx,
        num_clients_override=num_clients_override,
        expected_cos_beta_override=expected_cos_beta_override,
        reference_delta=reference_delta,
    )

    after_history_len = _get_history_length()

    attack_info = {
        "attack_applied": True,
        "method": "afr",
        "client_id": client_id,
        "round_idx": None if round_idx is None else int(round_idx),

        # strict AFR runtime values
        "formula_ready": bool(attacker.last_formula_ready),
        "sdfr_ratio": None if attacker.last_sdfr_ratio is None else float(attacker.last_sdfr_ratio),
        "curr_drift_norm": None if attacker.last_curr_drift_norm is None else float(attacker.last_curr_drift_norm),
        "prev_drift_norm": None if attacker.last_prev_drift_norm is None else float(attacker.last_prev_drift_norm),
        "num_clients": None if attacker.last_num_clients is None else int(attacker.last_num_clients),
        "expected_cos_beta": None if attacker.last_expected_cos_beta is None else float(attacker.last_expected_cos_beta),
        "selected_param_count": None if attacker.last_selected_param_count is None else int(attacker.last_selected_param_count),
        "selected_param_fraction": float(attacker.selected_param_fraction),
        "e_gprime": None if attacker.last_e_gprime is None else float(attacker.last_e_gprime),
        "egprime_estimator": str(attacker.egprime_estimator),
        "noise_multiplier": None if attacker.last_noise_multiplier is None else float(attacker.last_noise_multiplier),
        "noise_l2": None if attacker.last_noise_l2 is None else float(attacker.last_noise_l2),
        "gprime_l2": None if attacker.last_gprime_l2 is None else float(attacker.last_gprime_l2),

        # shared history diagnostics
        "history_len_before": int(before_history_len),
        "history_len_after": int(after_history_len),
        "warmup_strategy": attacker.warmup_strategy,

        # legacy fields kept for compatibility / transparency only
        "drift_weight": float(attacker.drift_weight),
        "prev_fake_weight": float(attacker.prev_fake_weight),
        "ref_benign_weight": float(attacker.ref_benign_weight),
        "legacy_noise_std": float(attacker.noise_std),
        "legacy_keep_prob": float(attacker.keep_prob),
        "legacy_target_norm_mode": attacker.target_norm_mode,
        "legacy_fixed_target_norm": attacker.fixed_target_norm,
        "legacy_norm_ema_alpha": float(attacker.norm_ema_alpha),
        "legacy_use_global_drift": bool(attacker.use_global_drift),
        "used_reference_delta": False,
        "legacy_use_reference_delta_flag": bool(use_reference_delta),
        "benign_results_count_seen": int(len(benign_results)),

        # clipping / norms
        "clip_l2_norm": None if attacker.clip_l2_norm is None else float(attacker.clip_l2_norm),
        "max_scale_ratio": attacker.max_scale_ratio,
        "before_l2": l2_norm_state_dict(honest_delta),
        "after_l2": l2_norm_state_dict(attacked_delta),
        "before_linf": linf_norm_state_dict(honest_delta),
        "after_linf": linf_norm_state_dict(attacked_delta),
    }

    return {
        "delta_state_dict": attacked_delta,
        "attack_info": attack_info,
    }


def apply_afr(context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Alias for compatibility with server candidate function names.
    """
    return attack(context)


def apply_attack(context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extra alias for compatibility.
    """
    return attack(context)


# ============================================================
# Debug / example
# ============================================================

if __name__ == "__main__":
    w_t_minus_2 = {
        "w": torch.tensor([1.0, 2.0, 3.0]),
        "b": torch.tensor([0.50]),
    }
    w_t_minus_1 = {
        "w": torch.tensor([1.10, 2.05, 2.95]),
        "b": torch.tensor([0.52]),
    }
    w_t = {
        "w": torch.tensor([1.16, 2.09, 2.92]),
        "b": torch.tensor([0.53]),
    }

    # one-shot strict AFR
    fake_delta = afr_attack_delta(
        current_global_state_dict=w_t,
        previous_global_state_dict=w_t_minus_1,
        previous_previous_global_state_dict=w_t_minus_2,
        num_clients=20,
        expected_cos_beta=0.0,
        selected_param_fraction=0.1,
        egprime_estimator="mean_abs",
        seed=42,
    )
    print("One-shot strict AFR delta L2:", l2_norm_state_dict(fake_delta))

    # server-style context
    reset_attackers()

    ctx_r1 = {
        "client_result": {
            "client_id": 1,
            "trained_delta_state_dict": zeros_like_state_dict(w_t_minus_2),
        },
        "global_state_dict": w_t_minus_2,
        "round_idx": 1,
        "attack_params": {
            "num_clients": 20,
            "expected_cos_beta": 0.0,
            "selected_param_fraction": 0.1,
            "warmup_strategy": "zero",
        },
    }
    out1 = attack(ctx_r1)
    print("Round 1 attack_info:", out1["attack_info"])

    ctx_r2 = {
        "client_result": {
            "client_id": 1,
            "trained_delta_state_dict": zeros_like_state_dict(w_t_minus_1),
        },
        "global_state_dict": w_t_minus_1,
        "round_idx": 2,
        "attack_params": {
            "num_clients": 20,
            "expected_cos_beta": 0.0,
            "selected_param_fraction": 0.1,
            "warmup_strategy": "zero",
        },
    }
    out2 = attack(ctx_r2)
    print("Round 2 attack_info:", out2["attack_info"])

    ctx_r3 = {
        "client_result": {
            "client_id": 1,
            "trained_delta_state_dict": zeros_like_state_dict(w_t),
        },
        "global_state_dict": w_t,
        "round_idx": 3,
        "attack_params": {
            "num_clients": 20,
            "expected_cos_beta": 0.0,
            "selected_param_fraction": 0.1,
            "warmup_strategy": "zero",
        },
    }
    out3 = attack(ctx_r3)
    print("Round 3 attack_info:", out3["attack_info"])