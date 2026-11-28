# svrfl/utility_manager.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set


class UtilityManager:
    """
    Cross-round utility / reputation manager for SVRFL-style defense.

    Main responsibilities:
        1. Maintain per-client utility score across rounds
        2. Maintain per-client reputation score across rounds
        3. Zero-out / suppress suspicious free-rider contribution
        4. Select clients whose utility is positive for aggregation
        5. Provide structured records for logging / debugging

    This class does NOT perform model aggregation.
    It only decides which client ids should be kept or filtered.
    """

    def __init__(
        self,
        all_client_ids: Sequence[int],
        alpha: float = 0.3,
        utility_init: float = 0.0,
        reputation_init: float = 0.0,
    ):
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must be in [0, 1].")

        self.all_client_ids: List[int] = sorted(int(cid) for cid in all_client_ids)
        self.alpha = float(alpha)

        self.utility_scores: Dict[int, float] = {
            int(cid): float(utility_init) for cid in self.all_client_ids
        }
        self.reputation_scores: Dict[int, float] = {
            int(cid): float(reputation_init) for cid in self.all_client_ids
        }

        self.history: List[Dict[str, Any]] = []

    # ============================================================
    # basic getters / clones
    # ============================================================

    def get_all_client_ids(self) -> List[int]:
        return list(self.all_client_ids)

    def get_utility_scores(self) -> Dict[int, float]:
        return copy.deepcopy(self.utility_scores)

    def get_reputation_scores(self) -> Dict[int, float]:
        return copy.deepcopy(self.reputation_scores)

    def get_utility(self, client_id: int) -> float:
        self._check_client_exists(client_id)
        return float(self.utility_scores[client_id])

    def get_reputation(self, client_id: int) -> float:
        self._check_client_exists(client_id)
        return float(self.reputation_scores[client_id])

    def get_history(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self.history)

    # ============================================================
    # internal helpers
    # ============================================================

    def _check_client_exists(self, client_id: int) -> None:
        if int(client_id) not in self.utility_scores:
            raise KeyError(f"Unknown client_id: {client_id}")

    def _check_clients_exist(self, client_ids: Sequence[int]) -> None:
        for cid in client_ids:
            self._check_client_exists(int(cid))

    @staticmethod
    def _sorted_unique_client_ids(client_ids: Sequence[int]) -> List[int]:
        return sorted(set(int(cid) for cid in client_ids))

    @staticmethod
    def _safe_div(a: float, b: float, eps: float = 1e-12) -> float:
        return float(a / (b + eps))

    # ============================================================
    # shapley preprocessing
    # ============================================================

    def build_effective_shapley_dict(
        self,
        shapley_dict: Mapping[int, float],
        participating_client_ids: Sequence[int],
        free_rider_ids: Optional[Sequence[int]] = None,
        zero_out_detected_free_riders: bool = True,
    ) -> Dict[int, float]:
        """
        Build the effective per-round shapley dict used for utility update.

        Typical usage:
            - start from raw shapley_dict
            - if a client is detected as free-rider, optionally force its
              shapley contribution to 0.0 before updating utility.

        Returns a dict only over participating clients.
        """
        participating_client_ids = self._sorted_unique_client_ids(participating_client_ids)
        self._check_clients_exist(participating_client_ids)

        effective: Dict[int, float] = {}
        fr_set: Set[int] = set(int(cid) for cid in (free_rider_ids or []))

        for cid in participating_client_ids:
            if cid not in shapley_dict:
                raise KeyError(f"Missing shapley value for participating client_id={cid}")

            sv = float(shapley_dict[cid])

            if zero_out_detected_free_riders and cid in fr_set:
                sv = 0.0

            effective[cid] = float(sv)

        return effective

    # ============================================================
    # utility update
    # ============================================================

    def update_utilities(
        self,
        shapley_dict: Mapping[int, float],
        participating_client_ids: Sequence[int],
        free_rider_ids: Optional[Sequence[int]] = None,
        zero_out_detected_free_riders: bool = True,
        round_idx: Optional[int] = None,
        record_history: bool = True,
    ) -> Dict[str, Any]:
        """
        Update utility scores for participating clients.

        Rule:
            u_i <- alpha * u_i + (1 - alpha) * sv_i_effective

        where sv_i_effective may be zeroed if the client was detected as free-rider.

        Non-participating clients keep their previous utility unchanged.
        """
        participating_client_ids = self._sorted_unique_client_ids(participating_client_ids)
        self._check_clients_exist(participating_client_ids)

        before_scores = {
            cid: float(self.utility_scores[cid])
            for cid in participating_client_ids
        }

        effective_shapley = self.build_effective_shapley_dict(
            shapley_dict=shapley_dict,
            participating_client_ids=participating_client_ids,
            free_rider_ids=free_rider_ids,
            zero_out_detected_free_riders=zero_out_detected_free_riders,
        )

        updated_scores: Dict[int, float] = {}
        for cid in participating_client_ids:
            old_u = float(self.utility_scores[cid])
            sv = float(effective_shapley[cid])

            new_u = self.alpha * old_u + (1.0 - self.alpha) * sv
            self.utility_scores[cid] = float(new_u)
            updated_scores[cid] = float(new_u)

        after_scores = {
            cid: float(self.utility_scores[cid])
            for cid in participating_client_ids
        }

        result = {
            "round_idx": round_idx,
            "alpha": float(self.alpha),
            "participating_client_ids": list(participating_client_ids),
            "free_rider_ids": self._sorted_unique_client_ids(free_rider_ids or []),
            "zero_out_detected_free_riders": bool(zero_out_detected_free_riders),
            "before_scores": before_scores,
            "effective_shapley": effective_shapley,
            "after_scores": after_scores,
            "updated_scores": updated_scores,
        }

        if record_history:
            self.history.append({
                "type": "utility_update",
                **copy.deepcopy(result),
            })

        return result

    # ============================================================
    # utility-based selection
    # ============================================================

    def get_positive_utility_client_ids(
        self,
        participating_client_ids: Sequence[int],
        strict_positive: bool = True,
    ) -> List[int]:
        """
        Return participating client ids whose utility is positive.

        strict_positive=True:
            keep if utility > 0
        strict_positive=False:
            keep if utility >= 0
        """
        participating_client_ids = self._sorted_unique_client_ids(participating_client_ids)
        self._check_clients_exist(participating_client_ids)

        kept: List[int] = []
        for cid in participating_client_ids:
            u = float(self.utility_scores[cid])
            if strict_positive:
                if u > 0.0:
                    kept.append(cid)
            else:
                if u >= 0.0:
                    kept.append(cid)

        return kept

    def get_non_positive_utility_client_ids(
        self,
        participating_client_ids: Sequence[int],
        strict_positive: bool = True,
    ) -> List[int]:
        """
        Complement of get_positive_utility_client_ids within participating clients.
        """
        participating_client_ids = self._sorted_unique_client_ids(participating_client_ids)
        kept = set(self.get_positive_utility_client_ids(
            participating_client_ids=participating_client_ids,
            strict_positive=strict_positive,
        ))
        dropped = [cid for cid in participating_client_ids if cid not in kept]
        return dropped

    def build_aggregation_decision(
        self,
        participating_client_ids: Sequence[int],
        strict_positive: bool = True,
        fallback_keep_all_if_empty: bool = False,
        round_idx: Optional[int] = None,
        record_history: bool = True,
    ) -> Dict[str, Any]:
        """
        Build a filtering decision for the current round.

        Returns:
            {
                "keep_client_ids": [...],
                "drop_client_ids": [...],
                "utility_scores": {...},
                "fallback_used": bool,
                ...
            }

        If fallback_keep_all_if_empty=True and no client has positive utility,
        keep all participating clients as a safety fallback.
        """
        participating_client_ids = self._sorted_unique_client_ids(participating_client_ids)
        self._check_clients_exist(participating_client_ids)

        utility_snapshot = {
            cid: float(self.utility_scores[cid]) for cid in participating_client_ids
        }

        keep_client_ids = self.get_positive_utility_client_ids(
            participating_client_ids=participating_client_ids,
            strict_positive=strict_positive,
        )

        fallback_used = False
        if len(keep_client_ids) == 0 and fallback_keep_all_if_empty:
            keep_client_ids = list(participating_client_ids)
            fallback_used = True

        drop_client_ids = [cid for cid in participating_client_ids if cid not in set(keep_client_ids)]

        result = {
            "round_idx": round_idx,
            "strict_positive": bool(strict_positive),
            "fallback_keep_all_if_empty": bool(fallback_keep_all_if_empty),
            "fallback_used": bool(fallback_used),
            "participating_client_ids": list(participating_client_ids),
            "utility_scores": utility_snapshot,
            "keep_client_ids": list(keep_client_ids),
            "drop_client_ids": list(drop_client_ids),
            "num_keep": int(len(keep_client_ids)),
            "num_drop": int(len(drop_client_ids)),
        }

        if record_history:
            self.history.append({
                "type": "aggregation_decision",
                **copy.deepcopy(result),
            })

        return result

    # ============================================================
    # reputation update
    # ============================================================

    def penalize_free_riders(
        self,
        free_rider_ids: Sequence[int],
        penalty_value: float = 1.0,
        round_idx: Optional[int] = None,
        record_history: bool = True,
    ) -> Dict[str, Any]:
        """
        Apply a direct reputation penalty to detected free-riders.

        Default:
            reputation[cid] -= penalty_value
        """
        free_rider_ids = self._sorted_unique_client_ids(free_rider_ids)
        self._check_clients_exist(free_rider_ids)

        before_scores = {
            cid: float(self.reputation_scores[cid]) for cid in free_rider_ids
        }

        for cid in free_rider_ids:
            self.reputation_scores[cid] = float(self.reputation_scores[cid] - penalty_value)

        after_scores = {
            cid: float(self.reputation_scores[cid]) for cid in free_rider_ids
        }

        result = {
            "round_idx": round_idx,
            "free_rider_ids": list(free_rider_ids),
            "penalty_value": float(penalty_value),
            "before_scores": before_scores,
            "after_scores": after_scores,
        }

        if record_history:
            self.history.append({
                "type": "free_rider_penalty",
                **copy.deepcopy(result),
            })

        return result

    def update_reputations_after_round(
        self,
        participating_client_ids: Sequence[int],
        accepted_client_ids: Sequence[int],
        accepted_reward: float = 1.0,
        rejected_penalty: float = 0.0,
        round_idx: Optional[int] = None,
        record_history: bool = True,
    ) -> Dict[str, Any]:
        """
        Update reputation after the aggregation decision.

        Typical interpretation:
            - accepted client: reputation += accepted_reward
            - rejected client: reputation -= rejected_penalty

        This is intentionally simple and configurable.
        """
        participating_client_ids = self._sorted_unique_client_ids(participating_client_ids)
        accepted_client_ids = self._sorted_unique_client_ids(accepted_client_ids)

        self._check_clients_exist(participating_client_ids)
        self._check_clients_exist(accepted_client_ids)

        participating_set = set(participating_client_ids)
        accepted_set = set(accepted_client_ids)

        invalid_accepted = accepted_set - participating_set
        if len(invalid_accepted) > 0:
            raise ValueError(
                f"accepted_client_ids must be subset of participating_client_ids, got extra={sorted(invalid_accepted)}"
            )

        rejected_client_ids = sorted(participating_set - accepted_set)

        before_scores = {
            cid: float(self.reputation_scores[cid]) for cid in participating_client_ids
        }

        for cid in accepted_client_ids:
            self.reputation_scores[cid] = float(self.reputation_scores[cid] + accepted_reward)

        for cid in rejected_client_ids:
            self.reputation_scores[cid] = float(self.reputation_scores[cid] - rejected_penalty)

        after_scores = {
            cid: float(self.reputation_scores[cid]) for cid in participating_client_ids
        }

        result = {
            "round_idx": round_idx,
            "participating_client_ids": list(participating_client_ids),
            "accepted_client_ids": list(accepted_client_ids),
            "rejected_client_ids": list(rejected_client_ids),
            "accepted_reward": float(accepted_reward),
            "rejected_penalty": float(rejected_penalty),
            "before_scores": before_scores,
            "after_scores": after_scores,
        }

        if record_history:
            self.history.append({
                "type": "reputation_update",
                **copy.deepcopy(result),
            })

        return result

    # ============================================================
    # active-pool filtering by reputation
    # ============================================================

    def get_negative_reputation_client_ids(
        self,
        candidate_client_ids: Optional[Sequence[int]] = None,
        strict_negative: bool = True,
    ) -> List[int]:
        """
        Return clients with negative reputation.

        strict_negative=True:
            reputation < 0
        strict_negative=False:
            reputation <= 0
        """
        if candidate_client_ids is None:
            candidate_client_ids = self.all_client_ids

        candidate_client_ids = self._sorted_unique_client_ids(candidate_client_ids)
        self._check_clients_exist(candidate_client_ids)

        dropped: List[int] = []
        for cid in candidate_client_ids:
            r = float(self.reputation_scores[cid])
            if strict_negative:
                if r < 0.0:
                    dropped.append(cid)
            else:
                if r <= 0.0:
                    dropped.append(cid)

        return dropped

    def get_active_client_ids_by_reputation(
        self,
        candidate_client_ids: Optional[Sequence[int]] = None,
        strict_negative: bool = True,
    ) -> List[int]:
        """
        Return clients whose reputation is not negative.
        """
        if candidate_client_ids is None:
            candidate_client_ids = self.all_client_ids

        candidate_client_ids = self._sorted_unique_client_ids(candidate_client_ids)
        dropped = set(self.get_negative_reputation_client_ids(
            candidate_client_ids=candidate_client_ids,
            strict_negative=strict_negative,
        ))
        active = [cid for cid in candidate_client_ids if cid not in dropped]
        return active

    def build_active_pool_decision(
        self,
        candidate_client_ids: Optional[Sequence[int]] = None,
        strict_negative: bool = True,
        round_idx: Optional[int] = None,
        record_history: bool = True,
    ) -> Dict[str, Any]:
        """
        Build a decision describing which clients remain active according to reputation.
        """
        if candidate_client_ids is None:
            candidate_client_ids = self.all_client_ids

        candidate_client_ids = self._sorted_unique_client_ids(candidate_client_ids)
        self._check_clients_exist(candidate_client_ids)

        reputation_snapshot = {
            cid: float(self.reputation_scores[cid]) for cid in candidate_client_ids
        }

        active_client_ids = self.get_active_client_ids_by_reputation(
            candidate_client_ids=candidate_client_ids,
            strict_negative=strict_negative,
        )
        inactive_client_ids = [cid for cid in candidate_client_ids if cid not in set(active_client_ids)]

        result = {
            "round_idx": round_idx,
            "strict_negative": bool(strict_negative),
            "candidate_client_ids": list(candidate_client_ids),
            "reputation_scores": reputation_snapshot,
            "active_client_ids": list(active_client_ids),
            "inactive_client_ids": list(inactive_client_ids),
            "num_active": int(len(active_client_ids)),
            "num_inactive": int(len(inactive_client_ids)),
        }

        if record_history:
            self.history.append({
                "type": "active_pool_decision",
                **copy.deepcopy(result),
            })

        return result

    # ============================================================
    # one-stop per-round pipeline helper
    # ============================================================

    def process_round(
        self,
        participating_client_ids: Sequence[int],
        shapley_dict: Mapping[int, float],
        free_rider_ids: Optional[Sequence[int]] = None,
        zero_out_detected_free_riders: bool = True,
        strict_positive_utility: bool = True,
        fallback_keep_all_if_empty: bool = False,
        free_rider_penalty_value: float = 1.0,
        apply_free_rider_penalty: bool = True,
        accepted_reward: float = 1.0,
        rejected_penalty: float = 0.0,
        update_reputation_after_selection: bool = True,
        round_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        One-stop utility / reputation processing for a single round.

        Steps:
            1. Optionally penalize detected free-riders in reputation
            2. Update utilities using effective shapley
            3. Build keep/drop decision by utility positivity
            4. Optionally update reputations again using accepted/rejected decision

        Returns a structured round decision that is easy to insert into server logs.
        """
        participating_client_ids = self._sorted_unique_client_ids(participating_client_ids)
        free_rider_ids = self._sorted_unique_client_ids(free_rider_ids or [])

        self._check_clients_exist(participating_client_ids)
        self._check_clients_exist(free_rider_ids)

        penalty_record = None
        if apply_free_rider_penalty and len(free_rider_ids) > 0:
            penalty_record = self.penalize_free_riders(
                free_rider_ids=free_rider_ids,
                penalty_value=free_rider_penalty_value,
                round_idx=round_idx,
                record_history=True,
            )

        utility_record = self.update_utilities(
            shapley_dict=shapley_dict,
            participating_client_ids=participating_client_ids,
            free_rider_ids=free_rider_ids,
            zero_out_detected_free_riders=zero_out_detected_free_riders,
            round_idx=round_idx,
            record_history=True,
        )

        aggregation_decision = self.build_aggregation_decision(
            participating_client_ids=participating_client_ids,
            strict_positive=strict_positive_utility,
            fallback_keep_all_if_empty=fallback_keep_all_if_empty,
            round_idx=round_idx,
            record_history=True,
        )

        reputation_update_record = None
        if update_reputation_after_selection:
            reputation_update_record = self.update_reputations_after_round(
                participating_client_ids=participating_client_ids,
                accepted_client_ids=aggregation_decision["keep_client_ids"],
                accepted_reward=accepted_reward,
                rejected_penalty=rejected_penalty,
                round_idx=round_idx,
                record_history=True,
            )

        result = {
            "round_idx": round_idx,
            "participating_client_ids": list(participating_client_ids),
            "free_rider_ids": list(free_rider_ids),
            "penalty_record": penalty_record,
            "utility_record": utility_record,
            "aggregation_decision": aggregation_decision,
            "reputation_update_record": reputation_update_record,
            "utility_scores_snapshot": self.get_utility_scores(),
            "reputation_scores_snapshot": self.get_reputation_scores(),
        }

        self.history.append({
            "type": "round_process",
            **copy.deepcopy(result),
        })

        return result

    # ============================================================
    # summaries
    # ============================================================

    def summarize_utilities(
        self,
        client_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        if client_ids is None:
            client_ids = self.all_client_ids

        client_ids = self._sorted_unique_client_ids(client_ids)
        self._check_clients_exist(client_ids)

        values = [float(self.utility_scores[cid]) for cid in client_ids]
        if len(values) == 0:
            return {
                "count": 0,
                "mean": 0.0,
                "min": 0.0,
                "max": 0.0,
                "sum": 0.0,
            }

        return {
            "count": int(len(values)),
            "mean": float(sum(values) / len(values)),
            "min": float(min(values)),
            "max": float(max(values)),
            "sum": float(sum(values)),
        }

    def summarize_reputations(
        self,
        client_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        if client_ids is None:
            client_ids = self.all_client_ids

        client_ids = self._sorted_unique_client_ids(client_ids)
        self._check_clients_exist(client_ids)

        values = [float(self.reputation_scores[cid]) for cid in client_ids]
        if len(values) == 0:
            return {
                "count": 0,
                "mean": 0.0,
                "min": 0.0,
                "max": 0.0,
                "sum": 0.0,
            }

        return {
            "count": int(len(values)),
            "mean": float(sum(values) / len(values)),
            "min": float(min(values)),
            "max": float(max(values)),
            "sum": float(sum(values)),
        }

    def snapshot(
        self,
        client_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """
        Return a compact snapshot of current utility / reputation state.
        """
        if client_ids is None:
            client_ids = self.all_client_ids

        client_ids = self._sorted_unique_client_ids(client_ids)
        self._check_clients_exist(client_ids)

        return {
            "client_ids": list(client_ids),
            "utility_scores": {
                cid: float(self.utility_scores[cid]) for cid in client_ids
            },
            "reputation_scores": {
                cid: float(self.reputation_scores[cid]) for cid in client_ids
            },
            "utility_summary": self.summarize_utilities(client_ids),
            "reputation_summary": self.summarize_reputations(client_ids),
        }


# ============================================================
# small helper functions
# ============================================================

def build_utility_manager(
    all_client_ids: Sequence[int],
    alpha: float = 0.3,
    utility_init: float = 0.0,
    reputation_init: float = 0.0,
) -> UtilityManager:
    return UtilityManager(
        all_client_ids=all_client_ids,
        alpha=alpha,
        utility_init=utility_init,
        reputation_init=reputation_init,
    )


def summarize_round_process(round_process_record: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Compact summary helper for logging one process_round() output.
    """
    aggregation_decision = round_process_record.get("aggregation_decision", {})
    utility_scores_snapshot = round_process_record.get("utility_scores_snapshot", {})
    reputation_scores_snapshot = round_process_record.get("reputation_scores_snapshot", {})

    kept = aggregation_decision.get("keep_client_ids", [])
    dropped = aggregation_decision.get("drop_client_ids", [])
    fr_ids = round_process_record.get("free_rider_ids", [])

    return {
        "round_idx": round_process_record.get("round_idx", None),
        "num_participating": int(len(round_process_record.get("participating_client_ids", []))),
        "num_free_riders": int(len(fr_ids)),
        "free_rider_ids": list(fr_ids),
        "num_kept": int(len(kept)),
        "keep_client_ids": list(kept),
        "num_dropped": int(len(dropped)),
        "drop_client_ids": list(dropped),
        "utility_scores_snapshot": copy.deepcopy(utility_scores_snapshot),
        "reputation_scores_snapshot": copy.deepcopy(reputation_scores_snapshot),
    }