# utils/logger.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence


# ============================================================
# Basic filesystem helpers
# ============================================================

def ensure_dir(path: str) -> str:
    """
    Create directory if it does not exist.
    """
    os.makedirs(path, exist_ok=True)
    return path


def timestamp_str(fmt: str = "%Y%m%d_%H%M%S") -> str:
    """
    Return current timestamp string.
    """
    return datetime.now().strftime(fmt)


def make_experiment_dir(
    root_dir: str = "./runs",
    exp_name: str = "experiment",
    with_timestamp: bool = True,
) -> str:
    """
    Create experiment directory.

    Example:
        ./runs/mnist_fedavg_20260311_203000
    """
    ensure_dir(root_dir)

    if with_timestamp:
        exp_dir = os.path.join(root_dir, f"{exp_name}_{timestamp_str()}")
    else:
        exp_dir = os.path.join(root_dir, exp_name)

    ensure_dir(exp_dir)
    return exp_dir


# ============================================================
# JSON / JSONL / CSV helpers
# ============================================================

def save_json(obj: Any, file_path: str, indent: int = 2, ensure_ascii: bool = False) -> None:
    """
    Save object to a JSON file.
    """
    parent = os.path.dirname(file_path)
    if parent:
        ensure_dir(parent)

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=ensure_ascii)


def load_json(file_path: str) -> Any:
    """
    Load object from a JSON file.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(record: Dict[str, Any], file_path: str, ensure_ascii: bool = False) -> None:
    """
    Append one record to a JSONL file.
    """
    parent = os.path.dirname(file_path)
    if parent:
        ensure_dir(parent)

    with open(file_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=ensure_ascii) + "\n")


def save_jsonl(records: Sequence[Dict[str, Any]], file_path: str, ensure_ascii: bool = False) -> None:
    """
    Save multiple records to a JSONL file.
    """
    parent = os.path.dirname(file_path)
    if parent:
        ensure_dir(parent)

    with open(file_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=ensure_ascii) + "\n")


def save_csv(rows: Sequence[Dict[str, Any]], file_path: str, fieldnames: Optional[Sequence[str]] = None) -> None:
    """
    Save list[dict] to CSV.
    """
    parent = os.path.dirname(file_path)
    if parent:
        ensure_dir(parent)

    rows = list(rows)
    if len(rows) == 0:
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            pass
        return

    if fieldnames is None:
        key_set = set()
        for row in rows:
            key_set.update(row.keys())
        fieldnames = sorted(list(key_set))

    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ============================================================
# Logging formatter helpers
# ============================================================

def _default_log_format() -> str:
    return "[%(asctime)s] [%(levelname)s] %(message)s"


def _default_date_format() -> str:
    return "%Y-%m-%d %H:%M:%S"


# ============================================================
# Python logger builder
# ============================================================

def build_logger(
    name: str = "svrfl",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    console: bool = True,
    overwrite_handlers: bool = True,
) -> logging.Logger:
    """
    Build a standard logger with console/file handlers.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if overwrite_handlers and logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        fmt=_default_log_format(),
        datefmt=_default_date_format(),
    )

    if console:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        parent = os.path.dirname(log_file)
        if parent:
            ensure_dir(parent)

        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# ============================================================
# Utility for safe serialization
# ============================================================

def to_serializable(obj: Any) -> Any:
    """
    Recursively convert object into JSON-serializable form.
    """
    if obj is None:
        return None

    if isinstance(obj, (str, int, float, bool)):
        return obj

    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple, set)):
        return [to_serializable(v) for v in obj]

    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        try:
            obj = obj.detach().cpu()
        except Exception:
            pass

    if hasattr(obj, "tolist"):
        try:
            return obj.tolist()
        except Exception:
            pass

    if hasattr(obj, "__dict__"):
        try:
            return to_serializable(vars(obj))
        except Exception:
            pass

    return str(obj)


# ============================================================
# Main experiment logger class
# ============================================================

class ExperimentLogger:
    """
    Unified experiment logger for FL/SVRFL experiments.

    Directory layout example:
        runs/mnist_fedavg_20260311_203000/
            run.log
            config.json
            summary.json
            round_records.jsonl
            round_records.csv
            client_results_round_001.json
            detector_scores_round_001.json
            eval_analysis_round_020.json
    """

    def __init__(
        self,
        exp_name: str,
        root_dir: str = "./runs",
        exp_dir: Optional[str] = None,
        with_timestamp: bool = True,
        log_level: int = logging.INFO,
        console: bool = True,
    ):
        if exp_dir is None:
            exp_dir = make_experiment_dir(
                root_dir=root_dir,
                exp_name=exp_name,
                with_timestamp=with_timestamp,
            )
        else:
            ensure_dir(exp_dir)

        self.exp_name = exp_name
        self.root_dir = root_dir
        self.exp_dir = exp_dir

        self.paths = {
            "log_file": os.path.join(self.exp_dir, "run.log"),
            "config_file": os.path.join(self.exp_dir, "config.json"),
            "summary_file": os.path.join(self.exp_dir, "summary.json"),
            "round_jsonl": os.path.join(self.exp_dir, "round_records.jsonl"),
            "round_csv": os.path.join(self.exp_dir, "round_records.csv"),
            "detector_jsonl": os.path.join(self.exp_dir, "detector_records.jsonl"),
            "shapley_jsonl": os.path.join(self.exp_dir, "shapley_records.jsonl"),
        }

        self.logger = build_logger(
            name=f"svrfl.{exp_name}.{timestamp_str('%H%M%S')}",
            log_file=self.paths["log_file"],
            level=log_level,
            console=console,
            overwrite_handlers=True,
        )

        self._round_records_cache: List[Dict[str, Any]] = []

    # --------------------------------------------------------
    # basic log methods
    # --------------------------------------------------------
    def info(self, msg: str) -> None:
        self.logger.info(msg)

    def warning(self, msg: str) -> None:
        self.logger.warning(msg)

    def error(self, msg: str) -> None:
        self.logger.error(msg)

    def debug(self, msg: str) -> None:
        self.logger.debug(msg)

    # --------------------------------------------------------
    # config / summary
    # --------------------------------------------------------
    def save_config(self, config: Dict[str, Any]) -> None:
        config = to_serializable(config)
        save_json(config, self.paths["config_file"])
        self.info(f"Config saved to: {self.paths['config_file']}")

    def save_summary(self, summary: Dict[str, Any]) -> None:
        summary = to_serializable(summary)
        save_json(summary, self.paths["summary_file"])
        self.info(f"Summary saved to: {self.paths['summary_file']}")

    # --------------------------------------------------------
    # round records
    # --------------------------------------------------------
    @staticmethod
    def flatten_round_record(round_record: Dict[str, Any]) -> Dict[str, Any]:
        """
        Flatten a server round record for CSV storage.

        Compatible with outputs from fl/server.py.
        """
        out = {
            "round_idx": round_record.get("round_idx"),
            "strategy": round_record.get("strategy"),
            "num_selected_clients": round_record.get("num_selected_clients"),
            "num_malicious_selected": round_record.get("num_malicious_selected"),
            "malicious_client_ids": str(round_record.get("malicious_client_ids", [])),
        }

        attack_summary = round_record.get("attack_summary", {}) or {}
        out.update({
            "attack_enabled": attack_summary.get("enabled"),
            "attack_type": attack_summary.get("attack_type"),
            "attack_start_round": attack_summary.get("attack_start_round"),
            "attack_num_selected_clients": attack_summary.get("num_selected_clients"),
            "attack_num_malicious_selected": attack_summary.get("num_malicious_selected"),
            "attack_malicious_client_ids": str(attack_summary.get("malicious_client_ids", [])),
        })

        client_summary = round_record.get("client_summary", {}) or {}
        out.update({
            "client_num_clients": client_summary.get("num_clients"),
            "client_total_samples": client_summary.get("total_samples"),
            "client_malicious_clients": client_summary.get("malicious_clients"),
            "client_avg_final_epoch_loss": client_summary.get("avg_final_epoch_loss"),
            "client_avg_final_epoch_acc": client_summary.get("avg_final_epoch_acc"),
            "client_avg_delta_l2_norm": client_summary.get("avg_delta_l2_norm"),
            "client_avg_delta_linf_norm": client_summary.get("avg_delta_linf_norm"),
        })

        train_metrics = round_record.get("train_metrics", None)
        if train_metrics is not None:
            out.update({
                "train_loss": train_metrics.get("loss"),
                "train_acc": train_metrics.get("acc"),
                "train_num_samples": train_metrics.get("num_samples"),
            })

        test_metrics = round_record.get("test_metrics", None)
        if test_metrics is not None:
            out.update({
                "test_loss": test_metrics.get("loss"),
                "test_acc": test_metrics.get("acc"),
                "test_num_samples": test_metrics.get("num_samples"),
            })
        else:
            out.update({
                "test_loss": None,
                "test_acc": None,
                "test_num_samples": None,
            })

        val_metrics = round_record.get("validation_metrics", None)
        if val_metrics is not None:
            out.update({
                "val_loss": val_metrics.get("loss"),
                "val_acc": val_metrics.get("acc"),
                "val_num_samples": val_metrics.get("num_samples"),
            })
        else:
            out.update({
                "val_loss": None,
                "val_acc": None,
                "val_num_samples": None,
            })

        return out

    def log_round_record(
        self,
        round_record: Dict[str, Any],
        save_client_results: bool = False,
        include_client_results_in_jsonl: bool = True,
    ) -> None:
        """
        Log one server round record:
            - append raw jsonl
            - update cached csv rows
            - optional save client results to standalone json
        """
        record_for_jsonl = round_record
        if not include_client_results_in_jsonl and "client_results" in round_record:
            record_for_jsonl = {
                key: value for key, value in round_record.items()
                if key != "client_results"
            }
        serializable_record = to_serializable(record_for_jsonl)

        append_jsonl(serializable_record, self.paths["round_jsonl"])

        flat_row = self.flatten_round_record(serializable_record)
        self._round_records_cache.append(flat_row)
        save_csv(self._round_records_cache, self.paths["round_csv"])

        round_idx = round_record.get("round_idx", "unknown")
        self.info(f"Round record saved: round={round_idx}")

        if save_client_results and "client_results" in round_record:
            file_path = os.path.join(
                self.exp_dir,
                f"client_results_round_{int(round_idx):03d}.json"
                if isinstance(round_idx, int)
                else f"client_results_round_{round_idx}.json",
            )
            save_json(to_serializable(round_record["client_results"]), file_path)
            self.info(f"Client results saved to: {file_path}")

    # --------------------------------------------------------
    # detector / shapley / eval-analysis logs
    # --------------------------------------------------------
    def log_detector_record(self, record: Dict[str, Any]) -> None:
        append_jsonl(to_serializable(record), self.paths["detector_jsonl"])
        round_idx = record.get("round_idx", "unknown")
        self.info(f"Detector record saved: round={round_idx}")

    def log_shapley_record(self, record: Dict[str, Any]) -> None:
        append_jsonl(to_serializable(record), self.paths["shapley_jsonl"])
        round_idx = record.get("round_idx", "unknown")
        self.info(f"Shapley record saved: round={round_idx}")

    def save_detector_scores(
        self,
        round_idx: int,
        scores: Dict[int, float],
        file_name: Optional[str] = None,
    ) -> str:
        if file_name is None:
            file_name = f"detector_scores_round_{round_idx:03d}.json"

        path = os.path.join(self.exp_dir, file_name)
        save_json(to_serializable(scores), path)
        self.info(f"Detector scores saved to: {path}")
        return path

    def save_shapley_scores(
        self,
        round_idx: int,
        scores: Dict[int, float],
        file_name: Optional[str] = None,
    ) -> str:
        if file_name is None:
            file_name = f"shapley_scores_round_{round_idx:03d}.json"

        path = os.path.join(self.exp_dir, file_name)
        save_json(to_serializable(scores), path)
        self.info(f"Shapley scores saved to: {path}")
        return path

    def save_eval_analysis(
        self,
        analysis: Dict[str, Any],
        round_idx: Optional[int] = None,
        file_name: Optional[str] = None,
    ) -> str:
        """
        Save evaluation analysis, such as:
            - confusion matrix
            - per-class accuracy
            - label flipping metrics
        """
        if file_name is None:
            if round_idx is None:
                file_name = "eval_analysis.json"
            else:
                file_name = f"eval_analysis_round_{int(round_idx):03d}.json"

        path = os.path.join(self.exp_dir, file_name)
        save_json(to_serializable(analysis), path)
        if round_idx is None:
            self.info(f"Evaluation analysis saved to: {path}")
        else:
            self.info(f"Evaluation analysis saved: round={round_idx}, path={path}")
        return path

    # --------------------------------------------------------
    # generic save helpers
    # --------------------------------------------------------
    def save_json(self, obj: Any, file_name: str) -> str:
        path = os.path.join(self.exp_dir, file_name)
        save_json(to_serializable(obj), path)
        self.info(f"JSON saved to: {path}")
        return path

    def save_jsonl(self, records: Sequence[Dict[str, Any]], file_name: str) -> str:
        path = os.path.join(self.exp_dir, file_name)
        save_jsonl([to_serializable(r) for r in records], path)
        self.info(f"JSONL saved to: {path}")
        return path

    def save_csv(self, rows: Sequence[Dict[str, Any]], file_name: str) -> str:
        path = os.path.join(self.exp_dir, file_name)
        save_csv([to_serializable(r) for r in rows], path)
        self.info(f"CSV saved to: {path}")
        return path

    # --------------------------------------------------------
    # pretty log helpers
    # --------------------------------------------------------
    def log_section(self, title: str, char: str = "=") -> None:
        line = char * max(10, len(title) + 4)
        self.info(line)
        self.info(f"  {title}")
        self.info(line)

    def log_kv(self, data: Dict[str, Any], prefix: str = "") -> None:
        for k, v in data.items():
            self.info(f"{prefix}{k}: {v}")

    def log_round_brief(self, round_record: Dict[str, Any]) -> None:
        """
        Print concise round summary to console/log file.
        """
        round_idx = round_record.get("round_idx", "unknown")
        strategy = round_record.get("strategy", "unknown")
        num_selected = round_record.get("num_selected_clients", "unknown")
        num_malicious = round_record.get("num_malicious_selected", 0)

        client_summary = round_record.get("client_summary", {}) or {}
        test_metrics = round_record.get("test_metrics", {}) or {}
        val_metrics = round_record.get("validation_metrics", {}) or {}
        attack_summary = round_record.get("attack_summary", {}) or {}

        attack_enabled = attack_summary.get("enabled", False)
        attack_type = attack_summary.get("attack_type", None)

        msg = (
            f"Round {round_idx} | strategy={strategy} | selected={num_selected} | "
            f"malicious={num_malicious} | "
            f"client_loss={client_summary.get('avg_final_epoch_loss', None)} | "
            f"client_acc={client_summary.get('avg_final_epoch_acc', None)} | "
            f"test_acc={test_metrics.get('acc', None)} | "
            f"val_acc={val_metrics.get('acc', None)}"
        )

        if attack_enabled:
            msg += f" | attack={attack_type}"

        self.info(msg)

    def log_attack_round_summary(self, round_record: Dict[str, Any]) -> None:
        """
        Log more detailed attack info for one round if available.
        """
        attack_summary = round_record.get("attack_summary", None)
        if not attack_summary:
            return

        if not attack_summary.get("enabled", False):
            return

        round_idx = round_record.get("round_idx", "unknown")
        attack_type = attack_summary.get("attack_type", None)
        num_mal = attack_summary.get("num_malicious_selected", 0)
        mal_ids = attack_summary.get("malicious_client_ids", [])

        self.info(
            f"[Attack] round={round_idx} | type={attack_type} | "
            f"malicious_selected={num_mal} | ids={mal_ids}"
        )

    # --------------------------------------------------------
    # path helpers
    # --------------------------------------------------------
    def get_exp_dir(self) -> str:
        return self.exp_dir

    def get_path(self, key: str) -> str:
        if key not in self.paths:
            raise KeyError(f"Unknown path key: {key}")
        return self.paths[key]


# ============================================================
# Convenience functional APIs
# ============================================================

def create_experiment_logger(
    exp_name: str,
    root_dir: str = "./runs",
    with_timestamp: bool = True,
    log_level: int = logging.INFO,
    console: bool = True,
) -> ExperimentLogger:
    """
    Quick factory for ExperimentLogger.
    """
    return ExperimentLogger(
        exp_name=exp_name,
        root_dir=root_dir,
        with_timestamp=with_timestamp,
        log_level=log_level,
        console=console,
    )


# ============================================================
# Debug / example
# ============================================================

if __name__ == "__main__":
    logger = create_experiment_logger(
        exp_name="debug_logger",
        root_dir="./runs",
        with_timestamp=True,
        console=True,
    )

    logger.log_section("Experiment Start")

    config = {
        "dataset": "mnist",
        "model": "cnn_mnist",
        "strategy": "fedavg_delta",
        "num_rounds": 3,
        "client_fraction": 0.5,
    }
    logger.save_config(config)

    for r in range(1, 4):
        round_record = {
            "round_idx": r,
            "strategy": "fedavg_delta",
            "num_selected_clients": 10,
            "num_malicious_selected": 2,
            "malicious_client_ids": [1, 3],
            "attack_summary": {
                "enabled": True,
                "attack_type": "sign_flipping",
                "attack_start_round": 1,
                "num_selected_clients": 10,
                "num_malicious_selected": 2,
                "malicious_client_ids": [1, 3],
            },
            "client_summary": {
                "num_clients": 10,
                "total_samples": 5000,
                "malicious_clients": 2,
                "avg_final_epoch_loss": 0.5 / r,
                "avg_final_epoch_acc": 0.6 + 0.1 * r,
                "avg_delta_l2_norm": 2.0 / r,
                "avg_delta_linf_norm": 0.3 / r,
            },
            "test_metrics": {
                "loss": 0.8 / r,
                "acc": 0.5 + 0.1 * r,
                "num_samples": 10000,
            },
            "validation_metrics": {
                "loss": 0.9 / r,
                "acc": 0.45 + 0.1 * r,
                "num_samples": 100,
            },
            "client_results": [
                {"client_id": 0, "num_samples": 500, "is_malicious": False},
                {"client_id": 1, "num_samples": 480, "is_malicious": True},
            ],
        }

        logger.log_round_record(round_record, save_client_results=True)
        logger.log_round_brief(round_record)
        logger.log_attack_round_summary(round_record)

        detector_record = {
            "round_idx": r,
            "scores": {0: 0.1 * r, 1: 0.9 - 0.1 * r},
            "threshold": 0.5,
            "predicted_free_riders": [1] if r == 1 else [],
        }
        logger.log_detector_record(detector_record)

        shapley_record = {
            "round_idx": r,
            "scores": {0: 0.02 * r, 1: -0.01 * r},
        }
        logger.log_shapley_record(shapley_record)

    logger.save_eval_analysis(
        {
            "acc": 0.98,
            "source_class_acc": 0.65,
            "target_class_acc": 0.93,
            "source_to_target_rate": 0.28,
            "per_class_acc": {i: 0.9 for i in range(10)},
            "confusion_matrix": [[1, 0], [0, 1]],
        },
        round_idx=3,
    )

    summary = {
        "best_test_acc": 0.8,
        "best_val_acc": 0.75,
        "final_test_acc": 0.8,
        "final_val_acc": 0.75,
    }
    logger.save_summary(summary)

    logger.log_section("Experiment Finished")
    logger.info(f"All outputs saved under: {logger.get_exp_dir()}")
