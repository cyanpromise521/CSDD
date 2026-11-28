"""Run the MNIST class-wise Shapley experiments used in the paper."""

from __future__ import annotations

import argparse
import itertools
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


PARTITIONS = ("iid", "dirichlet_0.1", "dirichlet_0.5", "dirichlet_1.0")
PAPER_ATTACKS = ("dfr", "sdfr", "afr")
ATTACKS = (*PAPER_ATTACKS, "tffr_afr")
RATIOS = (0.1, 0.3, 0.5)
SEEDS = (42, 43, 44, 45, 46)
N_CLIENTS = 20

# At 50% free riders, the Dirichlet experiments used seed-specific training
# horizons. The five entries in each row correspond to seeds 42 through 46.
# The rest of the main experiment used 60 rounds.
HALF_RATIO_ROUNDS = {
    ("dirichlet_0.1", "dfr"): (40, 50, 90, 60, 80),
    ("dirichlet_0.1", "sdfr"): (50, 90, 50, 60, 80),
    ("dirichlet_0.1", "afr"): (50, 90, 60, 60, 80),
    ("dirichlet_0.5", "dfr"): (90, 70, 80, 50, 60),
    ("dirichlet_0.5", "sdfr"): (40, 60, 80, 50, 50),
    ("dirichlet_0.5", "afr"): (70, 50, 80, 80, 50),
    ("dirichlet_1.0", "dfr"): (60, 70, 60, 80, 50),
    ("dirichlet_1.0", "sdfr"): (60, 60, 40, 60, 60),
    ("dirichlet_1.0", "afr"): (60, 50, 60, 60, 60),
}


@dataclass(frozen=True)
class Case:
    partition: str
    attack: str
    ratio: float
    seed: int
    rounds: int
    num_mc: int

    @property
    def name(self) -> str:
        ratio_pct = round(self.ratio * 100)
        return (
            f"mnist_{self.partition}_{self.attack}_r{ratio_pct}_"
            f"seed{self.seed}_rounds{self.rounds}_mc{self.num_mc}"
        )

    def malicious_ids(self) -> list[int]:
        start = 4 * SEEDS.index(self.seed)
        return [(start + i) % N_CLIENTS for i in range(round(self.ratio * N_CLIENTS))]


def selected(value, choices, matrix):
    if value is not None:
        return (value,)
    return choices if matrix else choices[:1]


def experiment_cases(args: argparse.Namespace) -> list[Case]:
    combinations = itertools.product(
        selected(args.partition, PARTITIONS, args.matrix),
        selected(args.attack, PAPER_ATTACKS, args.matrix),
        selected(args.ratio, RATIOS, args.matrix),
        selected(args.seed, SEEDS, args.matrix),
    )
    cases = []
    for partition, attack, ratio, seed in combinations:
        rounds = 60
        if ratio == 0.5 and partition != "iid":
            horizon_attack = "afr" if attack == "tffr_afr" else attack
            rounds = HALF_RATIO_ROUNDS[partition, horizon_attack][SEEDS.index(seed)]
        cases.append(Case(partition, attack, ratio, seed, args.rounds or rounds, args.num_mc))
    return cases


def training_config(case: Case, data_dir: Path, batch_dir: Path) -> dict:
    from experiments.run_mnist import (
        get_afr_class_contribution_shapley_config,
        get_dfr_class_contribution_shapley_config,
        get_sdfr_class_contribution_shapley_config,
        get_tffr_afr_class_contribution_shapley_config,
    )

    builders = {
        "afr": get_afr_class_contribution_shapley_config,
        "dfr": get_dfr_class_contribution_shapley_config,
        "sdfr": get_sdfr_class_contribution_shapley_config,
        "tffr_afr": get_tffr_afr_class_contribution_shapley_config,
    }
    config = builders[case.attack](use_paper_local_steps=True)
    partition_type, _, alpha = case.partition.partition("_")
    config.update(
        exp_name=case.name,
        run_root=str(batch_dir),
        data_dir=str(data_dir),
        seed=case.seed,
        partition_type=partition_type,
        dirichlet_alpha=float(alpha) if alpha else None,
        non_iid_p=None,
        dirichlet_min_samples=100,
        dirichlet_max_retries=100,
        n_clients=N_CLIENTS,
        malicious_client_ids=case.malicious_ids(),
        malicious_ratio=case.ratio,
        num_rounds=case.rounds,
        early_stopping_enabled=False,
        lr=0.01,
        local_steps=5,
        client_batch_size=64,
        client_fraction=0.5,
        aggregation_strategy="fedavg_delta",
        class_contribution_analysis_enabled=True,
        class_contribution_mode="shapley",
        class_contribution_shapley_method="mc",
        class_contribution_num_mc=case.num_mc,
        class_contribution_use_sample_weight=False,
        class_contribution_use_balanced_validation=True,
        class_contribution_samples_per_class=50,
        class_contribution_save_xlsx=False,
        svrfl_enabled=False,
        global_shapley_probe_enabled=False,
        save_client_results_each_round=True,
        save_client_results_json_each_round=False,
        save_client_results_in_round_jsonl=False,
        retain_client_results_after_analysis=False,
    )
    return config


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected an integer greater than zero")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", action="store_true", help="Run all combinations matching the filters.")
    parser.add_argument("--partition", choices=PARTITIONS)
    parser.add_argument("--attack", choices=ATTACKS, type=lambda name: name.lower().replace("-", "_"),
                        help="TFFR-AFR uses real local training and AFR uploads. Select it explicitly to run it.")
    parser.add_argument("--ratio", type=float, choices=RATIOS, help="Fraction of the 20 clients that are free riders.")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--rounds", type=positive_int, help="Override the paper's training horizon.")
    parser.add_argument("--num-mc", type=positive_int, default=10, help="Permutations per class and round (default 10).")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Torchvision MNIST cache root.")
    parser.add_argument("--output-root", type=Path, default=Path("runs"), help="Parent of a new, unique batch directory.")
    parser.add_argument("--dry-run", action="store_true", help="List cases without loading data or training.")
    args = parser.parse_args()
    cases = experiment_cases(args)
    if args.dry_run:
        for case in cases:
            print(case.name)
        print(f"{len(cases)} case(s)")
        return

    from experiments.run_mnist import run_mnist_experiment

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    mode = "matrix" if args.matrix else "single"
    batch_dir = Path(tempfile.mkdtemp(prefix=f"mnist-{mode}-", dir=output_root))
    print(f"Writing {len(cases)} run(s) to {batch_dir}", flush=True)
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case.name}", flush=True)
        run_mnist_experiment(training_config(case, args.data_dir.resolve(), batch_dir))
    print(f"Completed {len(cases)} run(s) in {batch_dir}", flush=True)
    print(f'Compute batch ROC-AUC with: python -m analysis.auc matrix "{batch_dir}"')


if __name__ == "__main__":
    main()
