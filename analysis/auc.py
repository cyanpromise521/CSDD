"""Compute CSDD ROC-AUC from full-precision per-participation Shapley vectors."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np


RECORDS_FILE = "class_contribution_records.csv"
CORE_CONDITIONS = set(product(
    ("iid", "dirichlet_0.1", "dirichlet_0.5", "dirichlet_1.0"),
    ("dfr", "sdfr", "afr"),
    (0.1, 0.3, 0.5),
))
CORE_SEEDS = {42, 43, 44, 45, 46}
STATISTICS = (
    "class_variance", "sum_positive", "variance_last1", "variance_last10",
    "variance_after_time_mean", "normalized_variance",
)


def client_score(history: dict[int, np.ndarray], statistic: str) -> float:
    """Reduce a client's observed round-to-vector mapping to one Table 4 score."""
    rounds = sorted(history)
    if statistic == "variance_last1":
        rounds = rounds[-1:]
    elif statistic == "variance_last10":
        rounds = rounds[-10:]
    vectors = np.stack([history[t] for t in rounds])
    if statistic == "variance_after_time_mean":
        return float(vectors.mean(axis=0).var(ddof=0))
    if statistic == "sum_positive":
        return float(np.maximum(vectors, 0.0).sum(axis=1).mean())
    variance = vectors.var(axis=1, ddof=0)
    if statistic == "normalized_variance":
        variance = variance / (np.square(vectors).mean(axis=1) + 1e-12)
    return mean(variance.tolist())


def score_run(records_path: Path, statistic: str = "class_variance") -> float:
    """Give each observed client one score, averaged over its actual participations."""
    labels: dict[int, int] = {}
    if statistic not in STATISTICS:
        raise ValueError(f"Unknown class-wise statistic: {statistic}")
    histories: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    with records_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"client_id", "is_attacker", "round", "class_vector_json"}
        missing = required.difference(rows.fieldnames or [])
        if missing:
            raise ValueError(f"{records_path}: missing columns {sorted(missing)}")
        for row in rows:
            try:
                client = int(row["client_id"])
                label = int(row["is_attacker"])
                round_id = int(row["round"])
                vector = np.asarray(json.loads(row["class_vector_json"]), dtype=float)
                if vector.shape != (10,) or not np.isfinite(vector).all():
                    raise ValueError("expected ten finite MNIST class contributions")
                if label not in (0, 1) or labels.setdefault(client, label) != label:
                    raise ValueError(f"invalid or inconsistent label for client {client}")
                if round_id in histories[client]:
                    raise ValueError(f"duplicate (client, round) {(client, round_id)}")
                histories[client][round_id] = vector
            except (TypeError, ValueError) as error:
                raise ValueError(f"{records_path}, line {rows.line_num}: {error}") from error

    scores = {client: client_score(history, statistic) for client, history in histories.items()}
    benign = [s for c, s in scores.items() if labels[c] == 0]
    riders = [s for c, s in scores.items() if labels[c] == 1]
    if not benign or not riders:
        raise ValueError(f"{records_path}: ROC-AUC requires observed clients of both roles")
    # The free rider is positive. Its suspicion score is the negative client score.
    favorable = sum((b > r) + 0.5 * (b == r) for b in benign for r in riders)
    return favorable / (len(benign) * len(riders))


def macro_summary(by_seed: dict) -> dict:
    seed_rows = [
        dict(seed=seed, conditions=len(values), mean_auc=mean(values.values()))
        for seed, values in sorted(by_seed.items())
    ]
    # Seed comparisons require a common set of conditions.
    cells = next(iter(by_seed.values())).keys()
    aligned = all(values.keys() == cells for values in by_seed.values())
    seed_means = [row["mean_auc"] for row in seed_rows]
    return {
        "by_seed": seed_rows,
        "same_conditions_across_seeds": aligned,
        "mean_of_seed_macro_aucs": mean(seed_means) if aligned else None,
        "sample_sd_of_seed_macro_aucs": stdev(seed_means) if aligned and len(seed_means) > 1 else None,
    }


def matrix_report(batch_dir: Path, statistic: str = "class_variance") -> dict:
    """Summarize each run independently, then aggregate conditions within each seed."""
    config_paths = sorted(batch_dir.rglob("config.json"))
    if not config_paths:
        raise ValueError(f"{batch_dir}: no run directories containing config.json")
    runs = []
    by_seed = defaultdict(dict)
    by_condition = defaultdict(list)
    partition_seeds = defaultdict(lambda: defaultdict(dict))
    for path in config_paths:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        partition = config["partition_type"]
        if partition == "dirichlet":
            partition = f"dirichlet_{float(config['dirichlet_alpha'])}"
        attack = config["attack_type"]
        ratio = float(config["malicious_ratio"])
        seed = int(config["seed"])
        condition = (partition, attack, ratio)
        if condition in by_seed[seed]:
            raise ValueError(f"{path}: multiple runs of {condition}, seed {seed}; select one batch")
        auc = score_run(path.with_name(RECORDS_FILE), statistic)
        by_seed[seed][condition] = auc
        by_condition[condition].append(auc)
        partition_seeds[partition][seed][condition] = auc
        runs.append(dict(partition=partition, attack=attack, ratio=ratio, seed=seed, auc=auc))

    condition_rows = [
        dict(partition=p, attack=a, ratio=r, seeds=len(aucs), mean_auc=mean(aucs))
        for (p, a, r), aucs in sorted(by_condition.items())
    ]
    full_grid = set(by_seed) == CORE_SEEDS and all(
        values.keys() == CORE_CONDITIONS for values in by_seed.values()
    )
    return {
        "statistic": statistic,
        "runs": runs,
        "by_condition": condition_rows,
        "by_partition": {p: macro_summary(seeds) for p, seeds in sorted(partition_seeds.items())},
        "core_condition_seed_grid_complete": full_grid,
        **macro_summary(by_seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="mode", required=True)
    run = subcommands.add_parser("run", help="Score a single run")
    run.add_argument("path", type=Path, help="Run directory or class_contribution_records.csv")
    matrix = subcommands.add_parser("matrix", help="Summarize a single matrix or subset batch")
    matrix.add_argument("path", type=Path, help="Batch directory created by the experiment runner")
    for subcommand in (run, matrix):
        subcommand.add_argument("--statistic", choices=STATISTICS, default="class_variance",
                                help="Client score from the MNIST ablations (default: class_variance)")
    args = parser.parse_args()
    try:
        if args.mode == "run":
            path = args.path / RECORDS_FILE if args.path.is_dir() else args.path
            report = {"statistic": args.statistic, "roc_auc": score_run(path, args.statistic)}
        else:
            report = matrix_report(args.path, args.statistic)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
