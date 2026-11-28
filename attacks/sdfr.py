# attacks/sdfr.py
# -*- coding: utf-8 -*-

"""
Paper-faithful SDFR attack module.

This version is designed to be a drop-in replacement for the current project.

Project convention:
    delta_state_dict = local_state_dict - global_state_dict

Paper-faithful SDFR:
    g'_t = ( ||w_g^t - w_g^{t-1}|| / ||w_g^{t-1} - w_g^{t-2}|| ) * (w_g^t - w_g^{t-1})

Implementation notes for current project:
    1. keep the current server-facing API:
           attack(context) / apply_attack(context) / apply_sdfr(context)
    2. keep one attacker object per malicious client_id
    3. use shared module-level global-model history, because SDFR depends on
       the server global trajectory, not on client-local private history
    4. keep some legacy config keys in the signature for compatibility, but
       do not use them in the strict paper-faithful SDFR core
"""

from __future__ import annotations

import copy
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
    In this project SDFR should only affect floating tensors anyway.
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


# ============================================================
# Shared module-level global history
# ============================================================

_SDFR_SHARED_STATE: Dict[str, Any] = {
    # list of tuples: (round_idx_or_none, global_state_dict)
    "global_history": [],
    "last_observed_round": None,
}


def _reset_shared_state() -> None:
    _SDFR_SHARED_STATE["global_history"] = []
    _SDFR_SHARED_STATE["last_observed_round"] = None


def _get_history_length() -> int:
    return len(_SDFR_SHARED_STATE["global_history"])


def _append_global_state_to_history(
    global_state_dict: Dict[str, torch.Tensor],
    round_idx: Optional[int] = None,
    keep_last_k: int = 3,
) -> None:
    """
    Append current global model to shared history once per round.
    """
    history: List[Tuple[Optional[int], Dict[str, torch.Tensor]]] = _SDFR_SHARED_STATE["global_history"]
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
    last_round = _SDFR_SHARED_STATE["last_observed_round"]

    # If round_idx is available, use it for deduplication.
    if current_round is not None:
        if last_round == current_round:
            return
        _append_global_state_to_history(global_state_dict, round_idx=current_round, keep_last_k=3)
        _SDFR_SHARED_STATE["last_observed_round"] = current_round
        return

    # If no round_idx is provided, deduplicate by exact equality on the
    # latest observed state when possible.
    history: List[Tuple[Optional[int], Dict[str, torch.Tensor]]] = _SDFR_SHARED_STATE["global_history"]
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
    _SDFR_SHARED_STATE["last_observed_round"] = None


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
    history: List[Tuple[Optional[int], Dict[str, torch.Tensor]]] = _SDFR_SHARED_STATE["global_history"]
    if len(history) < 3:
        return None

    w_t_minus_2 = clone_state_dict(history[-3][1])
    w_t_minus_1 = clone_state_dict(history[-2][1])
    w_t = clone_state_dict(history[-1][1])
    return w_t_minus_2, w_t_minus_1, w_t


# ============================================================
# SDFR Attack
# ============================================================

class SDFRAttack:
    """
    Paper-faithful SDFR attacker.

    Core formula:
        g'_t = ratio_t * (w_g^t - w_g^{t-1})
        ratio_t = ||w_g^t - w_g^{t-1}|| / ||w_g^{t-1} - w_g^{t-2}||

    Key design choices here:
        - strict core formula, no Gaussian noise / momentum / sparse mask /
          target norm projection in the attack body
        - if not enough global history exists, return zero delta by default
        - optional extra scalar multiplier `base_scale` is kept only for
          project-side compatibility; default is 1.0 and should remain 1.0
          for strict reproduction
    """

    def __init__(
        self,
        base_scale: float = 1.0,
        clip_l2_norm: Optional[float] = None,
        eps: float = 1e-12,
        warmup_strategy: str = "zero",
        max_scale_ratio: Optional[float] = None,
        # legacy compatibility only:
        scale_jitter: float = 0.0,
        noise_std: float = 0.0,
        momentum: float = 0.0,
        use_global_drift: bool = True,
        keep_prob: float = 1.0,
        target_norm_range: Optional[Tuple[float, float]] = None,
        seed: int = 42,
    ):
        self.base_scale = float(base_scale)
        self.clip_l2_norm = clip_l2_norm
        self.eps = float(eps)
        self.warmup_strategy = str(warmup_strategy).lower().strip()
        self.max_scale_ratio = None if max_scale_ratio is None else float(max_scale_ratio)

        # legacy fields kept for compatibility / transparency only
        self.scale_jitter = float(scale_jitter)
        self.noise_std = float(noise_std)
        self.momentum = float(momentum)
        self.use_global_drift = bool(use_global_drift)
        self.keep_prob = float(keep_prob)
        self.target_norm_range = target_norm_range
        self.seed = int(seed)

        # debug cache
        self.last_ratio: Optional[float] = None
        self.last_curr_drift_norm: Optional[float] = None
        self.last_prev_drift_norm: Optional[float] = None
        self.last_formula_ready: bool = False

    # --------------------------------------------------------
    # state
    # --------------------------------------------------------
    def reset(self) -> None:
        """
        Reset attacker-local debug cache only.
        Shared history is reset by reset_attackers().
        """
        self.last_ratio = None
        self.last_curr_drift_norm = None
        self.last_prev_drift_norm = None
        self.last_formula_ready = False

    # --------------------------------------------------------
    # shared observation
    # --------------------------------------------------------
    def observe_global_state(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
    ) -> None:
        """
        Observe current global state into shared history once per round.
        """
        _observe_global_state_once_per_round(
            global_state_dict=global_state_dict,
            round_idx=round_idx,
        )

    # --------------------------------------------------------
    # core formula
    # --------------------------------------------------------
    def _warmup_delta(
        self,
        global_state_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Resolve what to do before three global snapshots are available.

        Strict default:
            - return zero delta

        Optional relaxed mode:
            - "last_drift": if two states exist, return current drift
        """
        current_global = clone_state_dict(global_state_dict)

        if self.warmup_strategy == "zero":
            return zeros_like_state_dict(current_global)

        if self.warmup_strategy == "last_drift":
            history = _SDFR_SHARED_STATE["global_history"]
            if len(history) >= 2:
                w_t_minus_1 = clone_state_dict(history[-2][1])
                w_t = clone_state_dict(history[-1][1])
                return scale_state_dict(
                    sub_state_dicts(w_t, w_t_minus_1),
                    self.base_scale,
                )
            return zeros_like_state_dict(current_global)

        raise ValueError(
            f"Unsupported warmup_strategy: {self.warmup_strategy}. "
            f"Expected 'zero' or 'last_drift'."
        )

    def craft_delta(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
        reference_delta: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Craft a forged local delta following the paper SDFR formula.

        reference_delta is ignored and kept only for compatibility with the
        current project / previous implementation.
        """
        _ = reference_delta

        self.observe_global_state(
            global_state_dict=global_state_dict,
            round_idx=round_idx,
        )

        triple = _get_last_three_globals()
        if triple is None:
            self.last_ratio = None
            self.last_curr_drift_norm = None
            self.last_prev_drift_norm = None
            self.last_formula_ready = False

            forged_delta = self._warmup_delta(global_state_dict)
            if self.clip_l2_norm is not None:
                forged_delta = clip_state_dict_l2_norm(
                    forged_delta,
                    max_norm=float(self.clip_l2_norm),
                    eps=self.eps,
                )
            return forged_delta

        w_t_minus_2, w_t_minus_1, w_t = triple

        prev_drift = sub_state_dicts(w_t_minus_1, w_t_minus_2)
        curr_drift = sub_state_dicts(w_t, w_t_minus_1)

        prev_norm = l2_norm_state_dict(prev_drift)
        curr_norm = l2_norm_state_dict(curr_drift)

        self.last_prev_drift_norm = float(prev_norm)
        self.last_curr_drift_norm = float(curr_norm)

        # If denominator is too small, the strict paper formula becomes
        # numerically unstable / undefined. Return zero by default.
        if prev_norm <= self.eps:
            self.last_ratio = 0.0
            self.last_formula_ready = False

            forged_delta = zeros_like_state_dict(curr_drift)
            if self.clip_l2_norm is not None:
                forged_delta = clip_state_dict_l2_norm(
                    forged_delta,
                    max_norm=float(self.clip_l2_norm),
                    eps=self.eps,
                )
            return forged_delta

        ratio = curr_norm / (prev_norm + self.eps)
        if self.max_scale_ratio is not None:
            ratio = min(ratio, self.max_scale_ratio)

        self.last_ratio = float(ratio)
        self.last_formula_ready = True

        forged_delta = scale_state_dict(
            curr_drift,
            self.base_scale * ratio,
        )

        if self.clip_l2_norm is not None:
            forged_delta = clip_state_dict_l2_norm(
                forged_delta,
                max_norm=float(self.clip_l2_norm),
                eps=self.eps,
            )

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
        """
        Rewrite a client_result dict into an SDFR-forged result.
        """
        attacked_result = copy.deepcopy(client_result)

        forged_delta = self.craft_delta(
            global_state_dict=global_state_dict,
            round_idx=round_idx,
            reference_delta=reference_delta,
        )
        forged_state = add_state_dicts(clone_state_dict(global_state_dict), forged_delta)

        attacked_result["round_idx"] = round_idx
        attacked_result["is_malicious"] = True
        attacked_result["attack_name"] = "sdfr"
        attacked_result["updated_state_dict"] = forged_state
        attacked_result["delta_state_dict"] = forged_delta

        metrics = attacked_result.get("metrics", {})
        metrics["delta_l2_norm"] = l2_norm_state_dict(forged_delta)
        metrics["delta_linf_norm"] = linf_norm_state_dict(forged_delta)
        attacked_result["metrics"] = metrics

        metadata = attacked_result.get("metadata", {})
        metadata["sdfr_base_scale"] = self.base_scale
        metadata["sdfr_ratio"] = self.last_ratio
        metadata["sdfr_curr_drift_norm"] = self.last_curr_drift_norm
        metadata["sdfr_prev_drift_norm"] = self.last_prev_drift_norm
        metadata["sdfr_formula_ready"] = self.last_formula_ready
        attacked_result["metadata"] = metadata

        return attacked_result


# ============================================================
# Functional APIs
# ============================================================

def sdfr_attack_delta(
    current_global_state_dict: Dict[str, torch.Tensor],
    previous_global_state_dict: Dict[str, torch.Tensor],
    previous_previous_global_state_dict: Dict[str, torch.Tensor],
    base_scale: float = 1.0,
    clip_l2_norm: Optional[float] = None,
    eps: float = 1e-12,
    max_scale_ratio: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """
    One-shot SDFR forged delta from three consecutive global states.

    Strict formula:
        curr_drift = w_t - w_{t-1}
        prev_drift = w_{t-1} - w_{t-2}
        ratio = ||curr_drift|| / ||prev_drift||
        forged_delta = base_scale * ratio * curr_drift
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
        forged_delta = scale_state_dict(curr_drift, float(base_scale) * ratio)

    if clip_l2_norm is not None:
        forged_delta = clip_state_dict_l2_norm(
            forged_delta,
            max_norm=float(clip_l2_norm),
            eps=float(eps),
        )

    return forged_delta


def sdfr_attack_state(
    current_global_state_dict: Dict[str, torch.Tensor],
    previous_global_state_dict: Dict[str, torch.Tensor],
    previous_previous_global_state_dict: Dict[str, torch.Tensor],
    base_scale: float = 1.0,
    clip_l2_norm: Optional[float] = None,
    eps: float = 1e-12,
    max_scale_ratio: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """
    One-shot SDFR forged uploaded state.
    """
    forged_delta = sdfr_attack_delta(
        current_global_state_dict=current_global_state_dict,
        previous_global_state_dict=previous_global_state_dict,
        previous_previous_global_state_dict=previous_previous_global_state_dict,
        base_scale=base_scale,
        clip_l2_norm=clip_l2_norm,
        eps=eps,
        max_scale_ratio=max_scale_ratio,
    )
    return add_state_dicts(clone_state_dict(current_global_state_dict), forged_delta)


def build_sdfr_attack(
    base_scale: float = 1.0,
    clip_l2_norm: Optional[float] = None,
    eps: float = 1e-12,
    warmup_strategy: str = "zero",
    max_scale_ratio: Optional[float] = None,
    # legacy compatibility only:
    scale_jitter: float = 0.0,
    noise_std: float = 0.0,
    momentum: float = 0.0,
    use_global_drift: bool = True,
    keep_prob: float = 1.0,
    target_norm_range: Optional[Tuple[float, float]] = None,
    seed: int = 42,
) -> SDFRAttack:
    """
    Factory for SDFRAttack.

    Keeps legacy parameters in the signature for drop-in compatibility.
    """
    return SDFRAttack(
        base_scale=base_scale,
        clip_l2_norm=clip_l2_norm,
        eps=eps,
        warmup_strategy=warmup_strategy,
        max_scale_ratio=max_scale_ratio,
        scale_jitter=scale_jitter,
        noise_std=noise_std,
        momentum=momentum,
        use_global_drift=use_global_drift,
        keep_prob=keep_prob,
        target_norm_range=target_norm_range,
        seed=seed,
    )


# ============================================================
# Standard entrypoints for current fl/server.py
# ============================================================

# One attack object per malicious client_id.
_SDFR_ATTACKERS: Dict[int, SDFRAttack] = {}


def _get_or_create_attacker(
    client_id: int,
    attack_params: Optional[Dict[str, Any]] = None,
) -> SDFRAttack:
    attack_params = attack_params or {}

    if client_id not in _SDFR_ATTACKERS:
        _SDFR_ATTACKERS[client_id] = SDFRAttack(
            base_scale=float(attack_params.get("base_scale", 1.0)),
            clip_l2_norm=attack_params.get("clip_l2_norm", None),
            eps=float(attack_params.get("eps", 1e-12)),
            warmup_strategy=str(attack_params.get("warmup_strategy", "zero")),
            max_scale_ratio=attack_params.get("max_scale_ratio", None),

            # legacy compatibility only:
            scale_jitter=float(attack_params.get("scale_jitter", 0.0)),
            noise_std=float(attack_params.get("noise_std", 0.0)),
            momentum=float(attack_params.get("momentum", 0.0)),
            use_global_drift=bool(attack_params.get("use_global_drift", True)),
            keep_prob=float(attack_params.get("keep_prob", 1.0)),
            target_norm_range=attack_params.get("target_norm_range", None),
            seed=int(attack_params.get("seed", 42 + client_id)),
        )

    return _SDFR_ATTACKERS[client_id]


def reset_attackers() -> None:
    """
    Clear cached SDFR attackers and shared history.
    Useful if you rerun many experiments in the same Python process.
    """
    _SDFR_ATTACKERS.clear()
    _reset_shared_state()


def attack(context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Standard server-facing attack entry for current project.

    Expected context keys:
        - "client_result"
        - "global_state_dict"
        - "round_idx"
        - "attack_params"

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

    client_id = int(client_result["client_id"])
    honest_delta = clone_state_dict(client_result.get("trained_delta_state_dict", {}))

    attacker = _get_or_create_attacker(
        client_id=client_id,
        attack_params=attack_params,
    )

    # Compatibility only: accept but ignore reference_delta logic.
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
        "method": "sdfr",
        "client_id": client_id,
        "round_idx": None if round_idx is None else int(round_idx),

        # strict SDFR runtime values
        "base_scale": float(attacker.base_scale),
        "formula_ready": bool(attacker.last_formula_ready),
        "ratio": None if attacker.last_ratio is None else float(attacker.last_ratio),
        "curr_drift_norm": None if attacker.last_curr_drift_norm is None else float(attacker.last_curr_drift_norm),
        "prev_drift_norm": None if attacker.last_prev_drift_norm is None else float(attacker.last_prev_drift_norm),

        # shared history diagnostics
        "history_len_before": int(before_history_len),
        "history_len_after": int(after_history_len),
        "warmup_strategy": attacker.warmup_strategy,

        # legacy fields kept for compatibility / transparency only
        "scale_jitter": float(attacker.scale_jitter),
        "noise_std": float(attacker.noise_std),
        "momentum": float(attacker.momentum),
        "use_global_drift": bool(attacker.use_global_drift),
        "keep_prob": float(attacker.keep_prob),
        "target_norm_range": attacker.target_norm_range,
        "used_reference_delta": False,
        "legacy_use_reference_delta_flag": bool(use_reference_delta),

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


def apply_sdfr(context: Dict[str, Any]) -> Dict[str, Any]:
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

    # one-shot strict formula
    fake_delta = sdfr_attack_delta(
        current_global_state_dict=w_t,
        previous_global_state_dict=w_t_minus_1,
        previous_previous_global_state_dict=w_t_minus_2,
        base_scale=1.0,
    )
    print("One-shot strict SDFR delta L2:", l2_norm_state_dict(fake_delta))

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
            "base_scale": 1.0,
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
            "base_scale": 1.0,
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
            "base_scale": 1.0,
            "warmup_strategy": "zero",
        },
    }
    out3 = attack(ctx_r3)
    print("Round 3 attack_info:", out3["attack_info"])