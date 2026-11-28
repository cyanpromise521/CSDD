# fl/client.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from attacks import afr


class FLClient:
    """
    Basic federated learning client.

    Main responsibilities:
        1. Receive global model parameters
        2. Perform local training on local dataset
        3. Return local updated model and model delta
        4. Expose enough metadata for server-side attack injection / defense

    Important convention in this file:
        delta_state_dict = local_state_dict - global_state_dict

    Please keep this convention consistent in:
        - fl/server.py
        - fl/aggregator.py
        - attacks/*.py
        - baselines/*.py
        - svrfl/*.py

    Training control:
        - If local_steps is not None:
              perform fixed-number local SGD steps per round
          (paper-aligned mode for MNIST etc.)
        - Else:
              perform local_epochs full passes over train_loader
          (backward-compatible old mode)
    """

    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        train_loader: DataLoader,
        device: torch.device,
        criterion: Optional[nn.Module] = None,
        optimizer_name: str = "sgd",
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        local_epochs: int = 1,
        local_steps: Optional[int] = None,
        max_grad_norm: Optional[float] = None,
        is_malicious: bool = False,
        attack_name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.client_id = client_id
        self.model = model.to(device)
        self.train_loader = train_loader
        self.device = device

        self.criterion = criterion if criterion is not None else nn.CrossEntropyLoss()

        self.optimizer_name = optimizer_name.lower()
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay

        # old mode
        self.local_epochs = int(local_epochs)

        # new paper-aligned mode
        self.local_steps = None if local_steps is None else int(local_steps)

        self.max_grad_norm = max_grad_norm

        self.is_malicious = is_malicious
        self.attack_name = attack_name
        self.metadata = metadata if metadata is not None else {}

    # ============================================================
    # state_dict utilities
    # ============================================================
    def get_model_state(self) -> Dict[str, torch.Tensor]:
        """
        Return a detached CPU clone of current local model state_dict.
        """
        return {
            k: v.detach().cpu().clone()
            for k, v in self.model.state_dict().items()
        }

    def set_model_state(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """
        Load a CPU/GPU state_dict into local model.
        """
        self.model.load_state_dict(state_dict, strict=True)

    @staticmethod
    def clone_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Deep clone state_dict to CPU.
        """
        return {
            k: v.detach().cpu().clone()
            for k, v in state_dict.items()
        }

    @staticmethod
    def compute_model_delta(
        old_state: Dict[str, torch.Tensor],
        new_state: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute model delta:
            delta = new_state - old_state

        In this project we use:
            delta = local_state - global_state
        """
        delta = {}
        for k in old_state.keys():
            delta[k] = new_state[k] - old_state[k]
        return delta

    @staticmethod
    def add_model_delta(
        base_state: Dict[str, torch.Tensor],
        delta_state: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Recover state from:
            out = base_state + delta_state
        """
        out = {}
        for k in base_state.keys():
            out[k] = base_state[k] + delta_state[k]
        return out

    @staticmethod
    def flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Flatten a state_dict into a 1D tensor.
        Useful for norm computation / anomaly scoring / attack processing.
        """
        if len(state_dict) == 0:
            return torch.tensor([], dtype=torch.float32)

        return torch.cat(
            [v.reshape(-1).float().cpu() for v in state_dict.values()],
            dim=0
        )

    @staticmethod
    def compute_delta_l2_norm(delta_state_dict: Dict[str, torch.Tensor]) -> float:
        """
        Compute L2 norm of a model delta.
        """
        flat = FLClient.flatten_state_dict(delta_state_dict)
        if flat.numel() == 0:
            return 0.0
        return torch.norm(flat, p=2).item()

    @staticmethod
    def compute_delta_linf_norm(delta_state_dict: Dict[str, torch.Tensor]) -> float:
        """
        Compute Linf norm of a model delta.
        """
        flat = FLClient.flatten_state_dict(delta_state_dict)
        if flat.numel() == 0:
            return 0.0
        return torch.norm(flat, p=float("inf")).item()

    @staticmethod
    def compute_state_l2_norm(state_dict: Dict[str, torch.Tensor]) -> float:
        """
        Compute L2 norm of a state_dict.
        """
        flat = FLClient.flatten_state_dict(state_dict)
        if flat.numel() == 0:
            return 0.0
        return torch.norm(flat, p=2).item()

    # ============================================================
    # optimizer
    # ============================================================
    def _build_optimizer(self) -> torch.optim.Optimizer:
        """
        Build local optimizer.
        """
        if self.optimizer_name == "sgd":
            return torch.optim.SGD(
                self.model.parameters(),
                lr=self.lr,
                momentum=self.momentum,
                weight_decay=self.weight_decay,
            )
        elif self.optimizer_name == "adam":
            return torch.optim.Adam(
                self.model.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
            )
        else:
            raise ValueError(f"Unsupported optimizer_name: {self.optimizer_name}")

    # ============================================================
    # local train / eval
    # ============================================================
    def train_one_epoch(self, optimizer: torch.optim.Optimizer) -> Dict[str, float]:
        """
        Train local model for one full epoch over train_loader.

        Returns:
            {
                "loss": float,
                "acc": float,
                "num_samples": int,
                "num_steps": int
            }
        """
        self.model.train()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        total_steps = 0

        for batch in self.train_loader:
            if len(batch) < 2:
                raise ValueError(
                    "Each batch from train_loader must at least contain (inputs, targets)."
                )

            batch_x, batch_y = batch[0], batch[1]
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            optimizer.zero_grad()

            logits = self.model(batch_x)
            loss = self.criterion(logits, batch_y)
            loss.backward()

            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )

            optimizer.step()

            batch_size = batch_y.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == batch_y).sum().item()
            total_samples += batch_size
            total_steps += 1

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        avg_acc = total_correct / total_samples if total_samples > 0 else 0.0

        return {
            "loss": float(avg_loss),
            "acc": float(avg_acc),
            "num_samples": int(total_samples),
            "num_steps": int(total_steps),
        }

    def train_fixed_steps(
        self,
        optimizer: torch.optim.Optimizer,
        num_steps: int,
    ) -> Dict[str, float]:
        """
        Train local model for a fixed number of SGD steps.

        This is the paper-aligned mode when local training is specified
        by "steps" instead of "epochs".

        Important behavior:
            - one step = one mini-batch update = one optimizer.step()
            - if the dataloader is exhausted before reaching num_steps,
              restart iteration from the beginning

        Returns:
            {
                "loss": float,
                "acc": float,
                "num_samples": int,
                "num_steps": int
            }
        """
        if num_steps <= 0:
            return {
                "loss": 0.0,
                "acc": 0.0,
                "num_samples": 0,
                "num_steps": 0,
            }

        self.model.train()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        total_steps = 0

        train_iter = iter(self.train_loader)

        while total_steps < num_steps:
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                batch = next(train_iter)

            if len(batch) < 2:
                raise ValueError(
                    "Each batch from train_loader must at least contain (inputs, targets)."
                )

            batch_x, batch_y = batch[0], batch[1]
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            optimizer.zero_grad()

            logits = self.model(batch_x)
            loss = self.criterion(logits, batch_y)
            loss.backward()

            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )

            optimizer.step()

            batch_size = batch_y.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == batch_y).sum().item()
            total_samples += batch_size
            total_steps += 1

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        avg_acc = total_correct / total_samples if total_samples > 0 else 0.0

        return {
            "loss": float(avg_loss),
            "acc": float(avg_acc),
            "num_samples": int(total_samples),
            "num_steps": int(total_steps),
        }

    @torch.no_grad()
    def evaluate_local_trainset(self) -> Dict[str, float]:
        """
        Quick evaluation on the client's own training set.
        Mostly useful for debugging.
        """
        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch in self.train_loader:
            if len(batch) < 2:
                raise ValueError(
                    "Each batch from train_loader must at least contain (inputs, targets)."
                )

            batch_x, batch_y = batch[0], batch[1]
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            logits = self.model(batch_x)
            loss = self.criterion(logits, batch_y)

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

    # ============================================================
    # attack hook
    # ============================================================
    def apply_attack_to_update(
        self,
        global_state: Dict[str, torch.Tensor],
        trained_state: Dict[str, torch.Tensor],
        trained_delta: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Client-side attack hook.

        Current default behavior:
            - benign client: return trained_state unchanged
            - malicious client: still return trained_state unchanged
              (actual update-level attacks are recommended to be injected in server.py)

        Why keep this hook?
            - useful for future per-client custom attack behavior
            - useful for label/data-level manipulation clients
            - keeps client pipeline extensible

        Args:
            global_state: global model state before local training
            trained_state: locally trained state before attack
            trained_delta: trained_state - global_state
            round_idx: current round

        Returns:
            attacked_state_dict
        """
        _ = global_state
        _ = trained_delta
        _ = round_idx

        return trained_state

    # ============================================================
    # main local update API
    # ============================================================
    def local_update(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Main local training API.

        Steps:
            1. Load global model
            2. Train locally
               - fixed local_steps if provided
               - otherwise local_epochs full passes
            3. Compute trained delta
            4. Optionally apply client-side attack hook
            5. Return a unified result bundle

        Returned result format:
            {
                "client_id": int,
                "round_idx": Optional[int],
                "num_samples": int,
                "is_malicious": bool,
                "attack_name": Optional[str],

                # original reference
                "global_state_dict": ...,

                # honest local result before attack hook
                "trained_state_dict": ...,
                "trained_delta_state_dict": ...,

                # final client output after attack hook
                "updated_state_dict": ...,
                "delta_state_dict": ...,

                "metrics": {
                    "final_epoch_loss": float,
                    "final_epoch_acc": float,
                    "epoch_logs": [...],
                    "num_local_steps": int,
                    "trained_delta_l2_norm": float,
                    "trained_delta_linf_norm": float,
                    "delta_l2_norm": float,
                    "delta_linf_norm": float,
                },

                "metadata": {...}
            }
        """
        # 1) load global state
        self.set_model_state(global_state_dict)
        initial_state = self.get_model_state()

        # 2) local train
        optimizer = self._build_optimizer()

        epoch_logs = []
        total_local_steps = 0

        if self.local_steps is not None:
            # paper-aligned fixed-step mode
            stats = self.train_fixed_steps(optimizer, self.local_steps)
            stats["epoch"] = None
            stats["local_steps"] = int(self.local_steps)
            epoch_logs.append(stats)
            total_local_steps = int(stats.get("num_steps", 0))
        else:
            # backward-compatible epoch mode
            for epoch in range(self.local_epochs):
                stats = self.train_one_epoch(optimizer)
                stats["epoch"] = epoch + 1
                stats["local_steps"] = int(stats.get("num_steps", 0))
                epoch_logs.append(stats)
                total_local_steps += int(stats.get("num_steps", 0))

        # 3) honest local result
        trained_state = self.get_model_state()
        trained_delta = self.compute_model_delta(initial_state, trained_state)

        # 4) client-side attack hook
        attacked_state = self.apply_attack_to_update(
            global_state=initial_state,
            trained_state=trained_state,
            trained_delta=trained_delta,
            round_idx=round_idx,
        )

        attacked_delta = self.compute_model_delta(initial_state, attacked_state)

        # keep internal model consistent with final returned state
        self.set_model_state(attacked_state)

        num_samples = len(self.train_loader.dataset)

        result = {
            "client_id": int(self.client_id),
            "round_idx": round_idx,
            "num_samples": int(num_samples),
            "is_malicious": bool(self.is_malicious),
            "attack_name": self.attack_name,

            "global_state_dict": self.clone_state_dict(initial_state),

            "trained_state_dict": self.clone_state_dict(trained_state),
            "trained_delta_state_dict": self.clone_state_dict(trained_delta),

            "updated_state_dict": self.clone_state_dict(attacked_state),
            "delta_state_dict": self.clone_state_dict(attacked_delta),

            "metrics": {
                "final_epoch_loss": float(epoch_logs[-1]["loss"]) if epoch_logs else 0.0,
                "final_epoch_acc": float(epoch_logs[-1]["acc"]) if epoch_logs else 0.0,
                "epoch_logs": epoch_logs,
                "num_local_steps": int(total_local_steps),
                "trained_delta_l2_norm": self.compute_delta_l2_norm(trained_delta),
                "trained_delta_linf_norm": self.compute_delta_linf_norm(trained_delta),
                "delta_l2_norm": self.compute_delta_l2_norm(attacked_delta),
                "delta_linf_norm": self.compute_delta_linf_norm(attacked_delta),
            },
            "metadata": copy.deepcopy(self.metadata),
        }

        return result

    def local_update_with_stats(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Compatibility wrapper.
        Current local_update() already includes norm statistics,
        so this method simply calls local_update().
        """
        return self.local_update(
            global_state_dict=global_state_dict,
            round_idx=round_idx,
        )


# ============================================================
# Optional specialization: free-rider placeholder client
# ============================================================
class FreeRiderClient(FLClient):
    """
    Placeholder free-rider client.

    Current behavior:
        - does not perform real local training
        - starts from global model directly
        - passes its "update" through apply_attack_to_update()

    This is a convenient shell for later simulating:
        - DFR
        - SDFR
        - AFR
    """

    def local_update(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        # load global state
        self.set_model_state(global_state_dict)
        initial_state = self.get_model_state()

        # no real local training
        trained_state = self.get_model_state()
        trained_delta = self.compute_model_delta(initial_state, trained_state)

        # pass through attack hook
        attacked_state = self.apply_attack_to_update(
            global_state=initial_state,
            trained_state=trained_state,
            trained_delta=trained_delta,
            round_idx=round_idx,
        )
        attacked_delta = self.compute_model_delta(initial_state, attacked_state)

        # keep internal model consistent
        self.set_model_state(attacked_state)

        result = {
            "client_id": int(self.client_id),
            "round_idx": round_idx,
            "num_samples": int(len(self.train_loader.dataset)),
            "is_malicious": True,
            "attack_name": self.attack_name if self.attack_name is not None else "free_rider",

            "global_state_dict": self.clone_state_dict(initial_state),

            "trained_state_dict": self.clone_state_dict(trained_state),
            "trained_delta_state_dict": self.clone_state_dict(trained_delta),

            "updated_state_dict": self.clone_state_dict(attacked_state),
            "delta_state_dict": self.clone_state_dict(attacked_delta),

            "metrics": {
                "final_epoch_loss": None,
                "final_epoch_acc": None,
                "epoch_logs": [],
                "num_local_steps": 0,
                "trained_delta_l2_norm": self.compute_delta_l2_norm(trained_delta),
                "trained_delta_linf_norm": self.compute_delta_linf_norm(trained_delta),
                "delta_l2_norm": self.compute_delta_l2_norm(attacked_delta),
                "delta_linf_norm": self.compute_delta_linf_norm(attacked_delta),
            },
            "metadata": copy.deepcopy(self.metadata),
        }
        return result


class TFFRAFRClient(FLClient):
    """Run ordinary local training, then submit an AFR update in active rounds."""

    def local_update(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        round_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        enabled = self.metadata.get("attack_enabled", True)
        if enabled and round_idx is None:
            raise ValueError("TFFR-AFR requires a round index for the AFR trajectory.")

        result = super().local_update(global_state_dict, round_idx)
        if not enabled or round_idx < self.metadata.get("attack_start_round", 1):
            return result

        forged = afr.attack({
            "round_idx": round_idx,
            "global_state_dict": result["global_state_dict"],
            "client_result": result,
            "attack_params": self.metadata.get("attack_params", {}),
        })
        delta = forged["delta_state_dict"]
        info = forged["attack_info"]
        result["delta_state_dict"] = delta
        result["updated_state_dict"] = self.add_model_delta(result["global_state_dict"], delta)
        result["metrics"]["delta_l2_norm"] = info["after_l2"]
        result["metrics"]["delta_linf_norm"] = info["after_linf"]
        result["metadata"]["attack_info"] = {**info, "upload_source": "tffr_afr"}

        # Keep the genuinely trained model on this client. Only its scalar
        # training diagnostics accompany the substitute update in the result.
        del result["trained_state_dict"], result["trained_delta_state_dict"]
        return result


# ============================================================
# Factory
# ============================================================
def build_client(
    client_id: int,
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
    optimizer_name: str = "sgd",
    lr: float = 0.01,
    momentum: float = 0.0,
    weight_decay: float = 0.0,
    local_epochs: int = 1,
    local_steps: Optional[int] = None,
    max_grad_norm: Optional[float] = None,
    is_malicious: bool = False,
    attack_name: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    client_type: str = "standard",
) -> FLClient:
    """
    Client factory.

    Supported client_type:
        - "standard"
        - "free_rider"
        - "tffr_afr"
    """
    client_type = client_type.lower()

    if client_type == "standard":
        return FLClient(
            client_id=client_id,
            model=model,
            train_loader=train_loader,
            device=device,
            criterion=criterion,
            optimizer_name=optimizer_name,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            local_epochs=local_epochs,
            local_steps=local_steps,
            max_grad_norm=max_grad_norm,
            is_malicious=is_malicious,
            attack_name=attack_name,
            metadata=metadata,
        )

    elif client_type in {"free_rider", "tffr_afr"}:
        client_class = TFFRAFRClient if client_type == "tffr_afr" else FreeRiderClient
        return client_class(
            client_id=client_id,
            model=model,
            train_loader=train_loader,
            device=device,
            criterion=criterion,
            optimizer_name=optimizer_name,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            local_epochs=local_epochs,
            local_steps=local_steps,
            max_grad_norm=max_grad_norm,
            is_malicious=True,
            attack_name=attack_name if attack_name is not None else client_type,
            metadata=metadata,
        )

    else:
        raise ValueError(f"Unsupported client_type: {client_type}")
