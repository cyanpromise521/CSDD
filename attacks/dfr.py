# attacks/dfr.py
# -*- coding: utf-8 -*-

"""
Paper-faithful DFR attack module.

This version is designed to be a drop-in replacement for the current project.

Project convention:
    delta_state_dict = local_state_dict - global_state_dict

Paper-faithful DFR:
    g_t = phi(t) * epsilon_t
    epsilon_t ~ Gaussian white noise
    phi(t) ~= sigma * t^{-gamma}

Where:
    - t is the current training round
    - sigma can be estimated from the early global-update distribution,
      e.g. the first observed global drift (w_g^1 - w_g^0)
    - gamma is the decay factor (the paper uses gamma = 1 in experiments)

Implementation notes for current project:
    1. keep the current server-facing API:
           attack(context) / apply_attack(context) / apply_dfr(context)
    2. keep one attacker object per malicious client_id, so each malicious
       client has an independent RNG stream
    3. use a shared module-level global-model observation state to estimate
       sigma from the first observed global drift, instead of using global
       drift as the forged update direction
    4. preserve a few legacy parameter names for compatibility, but do not
       use "global drift as the attack body"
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
    DFR should only affect floating tensors anyway.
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


def build_dense_gaussian_noise_like(
    template_state_dict: Dict[str, torch.Tensor],
    std: float,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """
    Build dense element-wise Gaussian noise for floating tensors only:
        each coordinate ~ N(0, std^2)
    """
    std = float(std)
    if std <= 0.0:
        return zeros_like_state_dict(template_state_dict)

    out: Dict[str, torch.Tensor] = {}
    for k, v in template_state_dict.items():
        if v.dtype.is_floating_point:
            noise = torch.randn(
                size=v.shape,
                generator=generator,
                dtype=torch.float32,
            ) * std
            out[k] = noise.to(v.dtype).clone().cpu()
        else:
            out[k] = torch.zeros_like(v).cpu()
    return out


# ============================================================
# Shared module-level global observation state
# ============================================================

_DFR_SHARED_STATE: Dict[str, Any] = {
    # list of tuples: (round_idx_or_none, global_state_dict)
    "global_history": [],
    "last_observed_round": None,
    "sigma_estimate": None,
    "sigma_source": None,
}


def _reset_shared_state() -> None:
    _DFR_SHARED_STATE["global_history"] = []
    _DFR_SHARED_STATE["last_observed_round"] = None
    _DFR_SHARED_STATE["sigma_estimate"] = None
    _DFR_SHARED_STATE["sigma_source"] = None


def _get_history_length() -> int:
    return len(_DFR_SHARED_STATE["global_history"])


def _append_global_state_to_history(
    global_state_dict: Dict[str, torch.Tensor],
    round_idx: Optional[int] = None,
    keep_last_k: int = 2,
) -> None:
    """
    Keep only the latest few snapshots because DFR only needs the earliest
    observed drift once to estimate sigma, and then caches sigma.
    """
    history: List[Tuple[Optional[int], Dict[str, torch.Tensor]]] = _DFR_SHARED_STATE["global_history"]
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
    last_round = _DFR_SHARED_STATE["last_observed_round"]

    if current_round is not None:
        if last_round == current_round:
            return
        _append_global_state_to_history(global_state_dict, round_idx=current_round, keep_last_k=2)
        _DFR_SHARED_STATE["last_observed_round"] = current_round
        return

    history: List[Tuple[Optional[int], Dict[str, torch.Tensor]]] = _DFR_SHARED_STATE["global_history"]
    if len(history) > 0:
        _, last_state = history[-1]
        same = True
        for k in global_state_dict.keys():
            if not torch.equal(global_state_dict[k].cpu(), last_state[k].cpu()):
                same = False
                break
        if same:
            return

    _append_global_state_to_history(global_state_dict, round_idx=None, keep_last_k=2)
    _DFR_SHARED_STATE["last_observed_round"] = None


def _compute_sigma_from_delta(
    delta_state_dict: Dict[str, torch.Tensor],
    mode: str = "rms",
    eps: float = 1e-12,
) -> float:
    """
    Estimate scalar sigma from an observed global drift.

    Supported modes:
        - "rms":             sqrt(mean(delta^2))
        - "mean_abs":        mean(abs(delta))
        - "std":             standard deviation of flattened delta
        - "l2_over_sqrt_d":  ||delta||_2 / sqrt(d)
        - "linf":            ||delta||_inf
    """
    flat = flatten_state_dict(delta_state_dict)
    if flat.numel() == 0:
        return float(eps)

    mode = str(mode).lower().strip()
    if mode == "rms":
        val = float(torch.sqrt(torch.mean(flat ** 2)).item())
    elif mode == "mean_abs":
        val = float(flat.abs().mean().item())
    elif mode == "std":
        val = float(torch.std(flat, unbiased=False).item())
    elif mode == "l2_over_sqrt_d":
        val = float(torch.norm(flat, p=2).item() / math.sqrt(float(flat.numel())))
    elif mode == "linf":
        val = float(torch.norm(flat, p=float("inf")).item())
    else:
        raise ValueError(f"Unsupported sigma_estimator mode: {mode}")

    return max(abs(val), float(eps))


def _try_estimate_shared_sigma_from_history(
    sigma_estimator: str = "rms",
    sigma_scale: float = 1.0,
    eps: float = 1e-12,
) -> Tuple[Optional[float], bool, Optional[str]]:
    """
    Estimate sigma once from the first available observed global drift.

    Returns:
        (sigma, ready, source)
    """
    cached_sigma = _DFR_SHARED_STATE.get("sigma_estimate", None)
    cached_source = _DFR_SHARED_STATE.get("sigma_source", None)
    if cached_sigma is not None:
        return float(cached_sigma), True, None if cached_source is None else str(cached_source)

    history: List[Tuple[Optional[int], Dict[str, torch.Tensor]]] = _DFR_SHARED_STATE["global_history"]
    if len(history) < 2:
        return None, False, None

    prev_state = clone_state_dict(history[0][1])
    curr_state = clone_state_dict(history[1][1])
    drift = sub_state_dicts(curr_state, prev_state)

    sigma = _compute_sigma_from_delta(
        drift,
        mode=sigma_estimator,
        eps=eps,
    )
    sigma = max(float(sigma) * float(sigma_scale), float(eps))

    _DFR_SHARED_STATE["sigma_estimate"] = float(sigma)
    _DFR_SHARED_STATE["sigma_source"] = f"estimated_from_first_global_drift[{sigma_estimator}]"

    return float(sigma), True, str(_DFR_SHARED_STATE["sigma_source"])


# ============================================================
# DFR Attack
# ============================================================

class DFRAttack:
    """
    Paper-faithful DFR attacker.

    Core formula:
        g_t = phi(t) * epsilon_t
        epsilon_t ~ Gaussian white noise
        phi(t) ~= sigma * t^{-gamma}

    Important:
        - This implementation does NOT use global drift as the forged update
          direction.
        - Global trajectory is only used, when needed, to estimate sigma.
    """

    def __init__(
        self,
        sigma: Optional[float] = None,
        gamma: float = 1.0,
        sigma_estimator: str = "rms",
        sigma_scale: float = 1.0,
        clip_l2_norm: Optional[float] = None,
        eps: float = 1e-12,
        warmup_strategy: str = "zero",
        warmup_sigma: float = 0.0,
        seed: int = 42,

        # legacy compatibility only:
        scale: float = 1.0,
        noise_std: Optional[float] = None,
        momentum: float = 0.0,
        use_global_drift: bool = False,
    ):
        # legacy alias: old run_mnist.py may pass noise_std
        if sigma is None and noise_std is not None:
            sigma = float(noise_std)

        self.sigma = None if sigma is None else float(sigma)
        self.gamma = float(gamma)
        self.sigma_estimator = str(sigma_estimator).lower().strip()
        self.sigma_scale = float(sigma_scale) * float(scale)
        self.clip_l2_norm = clip_l2_norm
        self.eps = float(eps)
        self.warmup_strategy = str(warmup_strategy).lower().strip()
        self.warmup_sigma = float(warmup_sigma)
        self.seed = int(seed)

        # kept only for compatibility / transparency
        self.legacy_scale = float(scale)
        self.legacy_noise_std = None if noise_std is None else float(noise_std)
        self.legacy_momentum = float(momentum)
        self.legacy_use_global_drift = bool(use_global_drift)

        self.rng = torch.Generator()
        self.rng.manual_seed(self.seed)

        # debug cache
        self.last_sigma_ready: bool = False
        self.last_sigma_value: Optional[float] = None
        self.last_sigma_source: Optional[str] = None
        self.last_phi_t: Optional[float] = None
        self.last_round_used: Optional[int] = None

    # --------------------------------------------------------
    # state
    # --------------------------------------------------------
    def reset(self) -> None:
        self.rng = torch.Generator()
        self.rng.manual_seed(self.seed)

        self.last_sigma_ready = False
        self.last_sigma_value = None
        self.last_sigma_source = None
        self.last_phi_t = None
        self.last_round_used = None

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
    # helpers
    # --------------------------------------------------------
    def _resolve_round_value(self, round_idx: Optional[int]) -> int:
        """
        DFR needs t in phi(t) = sigma * t^{-gamma}.
        Use t=1 when round_idx is missing / invalid.
        """
        if round_idx is None:
            return 1
        return max(1, int(round_idx))

    def _resolve_sigma(self) -> Tuple[Optional[float], bool, Optional[str]]:
        """
        Resolve sigma in the following priority:
            1) explicit sigma (or legacy noise_std alias)
            2) shared estimate from first observed global drift
        """
        if self.sigma is not None:
            sigma = max(float(self.sigma) * float(self.sigma_scale), float(self.eps))
            return sigma, True, "explicit_sigma"

        return _try_estimate_shared_sigma_from_history(
            sigma_estimator=self.sigma_estimator,
            sigma_scale=self.sigma_scale,
            eps=self.eps,
        )

    def _warmup_delta(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Resolve what to do before sigma is available.

        Supported modes:
            - "zero": return zero delta
            - "fixed": use warmup_sigma * t^{-gamma} as noise scale
        """
        current_global = clone_state_dict(global_state_dict)
        t = self._resolve_round_value(round_idx)

        if self.warmup_strategy == "zero":
            return zeros_like_state_dict(current_global)

        if self.warmup_strategy == "fixed":
            phi_t = max(float(self.warmup_sigma), 0.0) * (float(t) ** (-float(self.gamma)))
            return build_dense_gaussian_noise_like(
                current_global,
                std=phi_t,
                generator=self.rng,
            )

        raise ValueError(
            f"Unsupported warmup_strategy: {self.warmup_strategy}. "
            f"Expected 'zero' or 'fixed'."
        )

    # --------------------------------------------------------
    # forge
    # --------------------------------------------------------
    def craft_delta(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
        reference_delta: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Craft a forged local delta following the paper DFR formula.

        reference_delta is ignored and kept only for compatibility with the
        current project / previous DFR implementation.
        """
        _ = reference_delta

        self.observe_global_state(
            global_state_dict=global_state_dict,
            round_idx=round_idx,
        )

        t = self._resolve_round_value(round_idx)
        sigma_value, sigma_ready, sigma_source = self._resolve_sigma()

        self.last_round_used = int(t)
        self.last_sigma_ready = bool(sigma_ready)
        self.last_sigma_value = None if sigma_value is None else float(sigma_value)
        self.last_sigma_source = None if sigma_source is None else str(sigma_source)

        if not sigma_ready or sigma_value is None:
            forged_delta = self._warmup_delta(
                global_state_dict=global_state_dict,
                round_idx=round_idx,
            )
            if self.clip_l2_norm is not None:
                forged_delta = clip_state_dict_l2_norm(
                    forged_delta,
                    max_norm=float(self.clip_l2_norm),
                    eps=self.eps,
                )
            self.last_phi_t = 0.0 if self.warmup_strategy == "zero" else float(self.warmup_sigma)
            return forged_delta

        phi_t = float(sigma_value) * (float(t) ** (-float(self.gamma)))
        phi_t = max(phi_t, 0.0)

        forged_delta = build_dense_gaussian_noise_like(
            global_state_dict,
            std=phi_t,
            generator=self.rng,
        )

        if self.clip_l2_norm is not None:
            forged_delta = clip_state_dict_l2_norm(
                forged_delta,
                max_norm=float(self.clip_l2_norm),
                eps=self.eps,
            )

        self.last_phi_t = float(phi_t)
        return forged_delta

    def craft_state(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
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
        reference_delta: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        attacked_result = copy.deepcopy(client_result)

        forged_delta = self.craft_delta(
            global_state_dict=global_state_dict,
            round_idx=round_idx,
            reference_delta=reference_delta,
        )
        forged_state = add_state_dicts(clone_state_dict(global_state_dict), forged_delta)

        attacked_result["round_idx"] = round_idx
        attacked_result["is_malicious"] = True
        attacked_result["attack_name"] = "dfr"
        attacked_result["updated_state_dict"] = forged_state
        attacked_result["delta_state_dict"] = forged_delta

        metrics = attacked_result.get("metrics", {})
        metrics["delta_l2_norm"] = l2_norm_state_dict(forged_delta)
        metrics["delta_linf_norm"] = linf_norm_state_dict(forged_delta)
        attacked_result["metrics"] = metrics

        metadata = attacked_result.get("metadata", {})
        metadata["dfr_sigma_ready"] = self.last_sigma_ready
        metadata["dfr_sigma_value"] = self.last_sigma_value
        metadata["dfr_sigma_source"] = self.last_sigma_source
        metadata["dfr_phi_t"] = self.last_phi_t
        metadata["dfr_round_used"] = self.last_round_used
        metadata["dfr_gamma"] = self.gamma
        metadata["dfr_sigma_estimator"] = self.sigma_estimator
        metadata["dfr_sigma_scale"] = self.sigma_scale

        # legacy transparency
        metadata["dfr_legacy_scale"] = self.legacy_scale
        metadata["dfr_legacy_noise_std"] = self.legacy_noise_std
        metadata["dfr_legacy_momentum"] = self.legacy_momentum
        metadata["dfr_legacy_use_global_drift"] = self.legacy_use_global_drift

        attacked_result["metadata"] = metadata
        return attacked_result


# ============================================================
# Functional APIs
# ============================================================

def dfr_attack_delta(
    global_state_dict: Dict[str, torch.Tensor],
    round_idx: int = 1,
    previous_global_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    sigma: Optional[float] = None,
    gamma: float = 1.0,
    sigma_estimator: str = "rms",
    sigma_scale: float = 1.0,
    clip_l2_norm: Optional[float] = None,
    eps: float = 1e-12,
    warmup_strategy: str = "zero",
    warmup_sigma: float = 0.0,
    seed: int = 42,

    # legacy compatibility only:
    scale: float = 1.0,
    noise_std: Optional[float] = None,
    momentum: float = 0.0,
    use_global_drift: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    One-shot DFR forged delta.

    If sigma is None and previous_global_state_dict is provided, this helper
    uses that drift to estimate sigma once. This is only for one-shot usage.
    """
    attack_obj = DFRAttack(
        sigma=sigma,
        gamma=gamma,
        sigma_estimator=sigma_estimator,
        sigma_scale=sigma_scale,
        clip_l2_norm=clip_l2_norm,
        eps=eps,
        warmup_strategy=warmup_strategy,
        warmup_sigma=warmup_sigma,
        seed=seed,

        # legacy compatibility only
        scale=scale,
        noise_std=noise_std,
        momentum=momentum,
        use_global_drift=use_global_drift,
    )

    if sigma is None and noise_std is None and previous_global_state_dict is not None:
        prev_state = clone_state_dict(previous_global_state_dict)
        curr_state = clone_state_dict(global_state_dict)
        drift = sub_state_dicts(curr_state, prev_state)
        sigma_est = _compute_sigma_from_delta(
            drift,
            mode=sigma_estimator,
            eps=eps,
        )
        attack_obj.sigma = max(float(sigma_est) * float(attack_obj.sigma_scale), float(eps))

    return attack_obj.craft_delta(
        global_state_dict=global_state_dict,
        round_idx=round_idx,
    )


def dfr_attack_state(
    global_state_dict: Dict[str, torch.Tensor],
    round_idx: int = 1,
    previous_global_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    sigma: Optional[float] = None,
    gamma: float = 1.0,
    sigma_estimator: str = "rms",
    sigma_scale: float = 1.0,
    clip_l2_norm: Optional[float] = None,
    eps: float = 1e-12,
    warmup_strategy: str = "zero",
    warmup_sigma: float = 0.0,
    seed: int = 42,

    # legacy compatibility only:
    scale: float = 1.0,
    noise_std: Optional[float] = None,
    momentum: float = 0.0,
    use_global_drift: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    One-shot DFR forged uploaded state.
    """
    forged_delta = dfr_attack_delta(
        global_state_dict=global_state_dict,
        round_idx=round_idx,
        previous_global_state_dict=previous_global_state_dict,
        sigma=sigma,
        gamma=gamma,
        sigma_estimator=sigma_estimator,
        sigma_scale=sigma_scale,
        clip_l2_norm=clip_l2_norm,
        eps=eps,
        warmup_strategy=warmup_strategy,
        warmup_sigma=warmup_sigma,
        seed=seed,

        # legacy compatibility only
        scale=scale,
        noise_std=noise_std,
        momentum=momentum,
        use_global_drift=use_global_drift,
    )
    return add_state_dicts(clone_state_dict(global_state_dict), forged_delta)


def build_dfr_attack(
    sigma: Optional[float] = None,
    gamma: float = 1.0,
    sigma_estimator: str = "rms",
    sigma_scale: float = 1.0,
    clip_l2_norm: Optional[float] = None,
    eps: float = 1e-12,
    warmup_strategy: str = "zero",
    warmup_sigma: float = 0.0,
    seed: int = 42,

    # legacy compatibility only:
    scale: float = 1.0,
    noise_std: Optional[float] = None,
    momentum: float = 0.0,
    use_global_drift: bool = False,
) -> DFRAttack:
    """
    Factory for DFRAttack.
    """
    return DFRAttack(
        sigma=sigma,
        gamma=gamma,
        sigma_estimator=sigma_estimator,
        sigma_scale=sigma_scale,
        clip_l2_norm=clip_l2_norm,
        eps=eps,
        warmup_strategy=warmup_strategy,
        warmup_sigma=warmup_sigma,
        seed=seed,

        # legacy compatibility only
        scale=scale,
        noise_std=noise_std,
        momentum=momentum,
        use_global_drift=use_global_drift,
    )


# ============================================================
# Standard entrypoints for current fl/server.py
# ============================================================

_DFR_ATTACKERS: Dict[int, DFRAttack] = {}


def _get_or_create_attacker(
    client_id: int,
    attack_params: Optional[Dict[str, Any]] = None,
) -> DFRAttack:
    attack_params = attack_params or {}

    if client_id not in _DFR_ATTACKERS:
        _DFR_ATTACKERS[client_id] = DFRAttack(
            sigma=attack_params.get("sigma", None),
            gamma=float(attack_params.get("gamma", 1.0)),
            sigma_estimator=str(attack_params.get("sigma_estimator", "rms")),
            sigma_scale=float(attack_params.get("sigma_scale", 1.0)),
            clip_l2_norm=attack_params.get("clip_l2_norm", None),
            eps=float(attack_params.get("eps", 1e-12)),
            warmup_strategy=str(attack_params.get("warmup_strategy", "zero")),
            warmup_sigma=float(attack_params.get("warmup_sigma", 0.0)),
            seed=int(attack_params.get("seed", 42 + client_id)),

            # legacy compatibility only
            scale=float(attack_params.get("scale", 1.0)),
            noise_std=attack_params.get("noise_std", None),
            momentum=float(attack_params.get("momentum", 0.0)),
            use_global_drift=bool(attack_params.get("use_global_drift", False)),
        )

    return _DFR_ATTACKERS[client_id]


def reset_attackers() -> None:
    """
    Clear cached DFR attackers and shared sigma-estimation state.
    Useful if you rerun many experiments in the same Python process.
    """
    _DFR_ATTACKERS.clear()
    _reset_shared_state()


def attack(context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Standard server-facing attack entry for current project.

    Expected context keys:
        - client_result
        - global_state_dict
        - round_idx
        - attack_params
    """
    client_result = context["client_result"]
    global_state_dict = context["global_state_dict"]
    round_idx = context.get("round_idx", None)
    attack_params = context.get("attack_params", {}) or {}

    client_id = int(client_result["client_id"])
    honest_delta = clone_state_dict(client_result.get("trained_delta_state_dict", {}))

    attacker = _get_or_create_attacker(
        client_id=client_id,
        attack_params=attack_params,
    )

    # compatibility only: accepted but ignored
    use_reference_delta = bool(attack_params.get("use_reference_delta", False))
    reference_delta = honest_delta if use_reference_delta else None

    before_history_len = _get_history_length()

    attacked_delta = attacker.craft_delta(
        global_state_dict=global_state_dict,
        round_idx=round_idx,
        reference_delta=reference_delta,
    )

    after_history_len = _get_history_length()

    attack_info = {
        "attack_applied": True,
        "method": "dfr",
        "client_id": client_id,
        "round_idx": None if round_idx is None else int(round_idx),

        # strict DFR runtime values
        "sigma_ready": bool(attacker.last_sigma_ready),
        "sigma_value": None if attacker.last_sigma_value is None else float(attacker.last_sigma_value),
        "sigma_source": attacker.last_sigma_source,
        "phi_t": None if attacker.last_phi_t is None else float(attacker.last_phi_t),
        "gamma": float(attacker.gamma),
        "sigma_estimator": str(attacker.sigma_estimator),
        "sigma_scale": float(attacker.sigma_scale),

        # shared observation diagnostics
        "history_len_before": int(before_history_len),
        "history_len_after": int(after_history_len),
        "warmup_strategy": attacker.warmup_strategy,
        "warmup_sigma": float(attacker.warmup_sigma),

        # legacy fields kept for compatibility / transparency only
        "legacy_scale": float(attacker.legacy_scale),
        "legacy_noise_std": attacker.legacy_noise_std,
        "legacy_momentum": float(attacker.legacy_momentum),
        "legacy_use_global_drift": bool(attacker.legacy_use_global_drift),
        "used_reference_delta": False,
        "legacy_use_reference_delta_flag": bool(use_reference_delta),

        # clipping / norms
        "clip_l2_norm": None if attacker.clip_l2_norm is None else float(attacker.clip_l2_norm),
        "before_l2": l2_norm_state_dict(honest_delta),
        "after_l2": l2_norm_state_dict(attacked_delta),
        "before_linf": linf_norm_state_dict(honest_delta),
        "after_linf": linf_norm_state_dict(attacked_delta),
    }

    return {
        "delta_state_dict": attacked_delta,
        "attack_info": attack_info,
    }


def apply_dfr(context: Dict[str, Any]) -> Dict[str, Any]:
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
    w0 = {
        "w": torch.tensor([1.0, 2.0, 3.0]),
        "b": torch.tensor([0.50]),
    }
    w1 = {
        "w": torch.tensor([1.10, 2.05, 2.95]),
        "b": torch.tensor([0.52]),
    }
    w2 = {
        "w": torch.tensor([1.16, 2.09, 2.92]),
        "b": torch.tensor([0.53]),
    }

    # one-shot, explicit sigma
    fake_delta_explicit = dfr_attack_delta(
        global_state_dict=w0,
        round_idx=1,
        sigma=0.05,
        gamma=1.0,
        seed=42,
    )
    print("Explicit-sigma DFR delta L2:", l2_norm_state_dict(fake_delta_explicit))

    # one-shot, estimate sigma from previous global drift
    fake_delta_est = dfr_attack_delta(
        global_state_dict=w1,
        previous_global_state_dict=w0,
        round_idx=2,
        sigma=None,
        gamma=1.0,
        sigma_estimator="rms",
        seed=42,
    )
    print("Estimated-sigma DFR delta L2:", l2_norm_state_dict(fake_delta_est))

    # server-style context
    reset_attackers()

    ctx_r1 = {
        "client_result": {
            "client_id": 1,
            "trained_delta_state_dict": zeros_like_state_dict(w0),
        },
        "global_state_dict": w0,
        "round_idx": 1,
        "attack_params": {
            # strict paper-style: let sigma be estimated later, round 1 warmup = zero
            "gamma": 1.0,
            "sigma_estimator": "rms",
            "warmup_strategy": "zero",
        },
    }
    out1 = attack(ctx_r1)
    print("Round 1 attack_info:", out1["attack_info"])

    ctx_r2 = {
        "client_result": {
            "client_id": 1,
            "trained_delta_state_dict": zeros_like_state_dict(w1),
        },
        "global_state_dict": w1,
        "round_idx": 2,
        "attack_params": {
            "gamma": 1.0,
            "sigma_estimator": "rms",
            "warmup_strategy": "zero",
        },
    }
    out2 = attack(ctx_r2)
    print("Round 2 attack_info:", out2["attack_info"])

    ctx_r3 = {
        "client_result": {
            "client_id": 1,
            "trained_delta_state_dict": zeros_like_state_dict(w2),
        },
        "global_state_dict": w2,
        "round_idx": 3,
        "attack_params": {
            "gamma": 1.0,
            "sigma_estimator": "rms",
            "warmup_strategy": "zero",
        },
    }
    out3 = attack(ctx_r3)
    print("Round 3 attack_info:", out3["attack_info"])