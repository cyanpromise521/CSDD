# CSDD

This repository contains the MNIST experiments for detecting free riders using the dispersion of class-wise Shapley values. It includes federated training, the ten-class Shapley estimator, and client-level ROC-AUC evaluation.

## Run one experiment

Use Python 3.10 in a fresh environment. The tested training environment used PyTorch 2.10 and torchvision 0.25. Training selects CUDA when available and otherwise runs on CPU. Run the commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m experiments.run_csdd --partition iid --attack dfr --ratio 0.3 --seed 42
```

Torchvision downloads the official MNIST split on first use. To reuse a local copy, pass `--data-dir` with the directory containing `MNIST/raw/`. Each invocation writes a fresh batch under `runs/` and prints its path. Use `--output-root` to select another location. Training data, checkpoints, and generated experiment results are excluded from version control.

For a short check of the training and scoring pipeline, use the following command. Its reduced round count and permutation budget are specific to this check.

```sh
python -m experiments.run_csdd --partition iid --attack dfr --ratio 0.5 --seed 42 --rounds 2 --num-mc 1
```

## Reproduce the main MNIST matrix

| Setting | Values |
| --- | --- |
| Client data distribution | IID or Dirichlet with α = 0.1, 0.5, or 1.0 |
| Free-rider behavior | DFR, SDFR, AFR |
| Free-rider fraction | 10%, 30%, 50% |
| Random seed | 42, 43, 44, 45, 46 |
| Clients and local training | 10 of 20 clients per round, 5 local SGD steps, batch size 64, learning rate 0.01, momentum 0.3 |
| Shapley evaluation | 50 reference images per digit from the official test split, 10 independently sampled permutations per class per round |

Preview the 180 cases with the first command. The second runs them. Add filters such as `--partition dirichlet_0.5 --attack sdfr` to run a subset. The runner uses each recorded training horizon directly, ranging from 40 to 90 rounds. The 500 reference images remain in the full-test accuracy evaluation. Actual FedAvg uses sample-size weights. Shapley coalition evaluation assigns equal weights to participating clients.

```sh
python -m experiments.run_csdd --matrix --dry-run
python -m experiments.run_csdd --matrix
```

## TFFR-AFR

In TFFR-AFR, each selected attacker trains on its own MNIST shard with the same local SGD schedule as a benign client. It keeps the trained model locally and uploads an update crafted by the existing AFR implementation from the broadcast model history. FedAvg and the class-wise Shapley estimator both consume the forged update. Ordinary AFR clients skip local optimization. Both conditions use the same AFR warm-up policy.

Run a single condition or all 60 TFFR-AFR conditions with these commands. Each condition uses the training horizon of its matching AFR partition, fraction and seed. The default 180-run paper matrix covers DFR, SDFR and AFR.

```sh
python -m experiments.run_csdd --attack tffr_afr --partition iid --ratio 0.3 --seed 42
python -m experiments.run_csdd --matrix --attack tffr_afr
```

Use the AUC commands below on the resulting batch to measure TFFR-AFR directly. The paper's original heatmap used illustrative TFFR-AFR values.

## Compute ROC-AUC

Use the printed batch path to summarize one or more runs. To score an individual run, use the subdirectory containing `class_contribution_records.csv`.

```sh
python -m analysis.auc matrix "path/to/batch"
python -m analysis.auc run "path/to/individual-run"
```

For each observed client participation, the evaluator reads the ten signed values from the full-precision `class_vector_json` field and computes their population variance. It then averages those variances over the rounds in which that client actually participated. The negative of that mean is the suspicion score. Free riders are the positive class, tied pairs receive half credit, and the score direction stays fixed even when ROC-AUC falls below 0.5. This reproduces the full-precision scoring protocol. The paper's archived heatmap uses a separately rounded version.

The matrix command reports ROC-AUC per run, averages conditions equally within each seed, and computes the mean and sample standard deviation across seed-level averages. Its JSON output also reports coverage of the 36 conditions and five seeds. Short runs can score only clients who were observed and require at least one client of each role.

The same records support the MNIST contribution-statistic and temporal ablations in Table 4. Both commands accept `--statistic`. The options are `class_variance` (default), `sum_positive`, `variance_last1`, `variance_last10`, `variance_after_time_mean`, and `normalized_variance`. For example, this command scores each client's ten most recent participations.

```sh
python -m analysis.auc matrix "path/to/batch" --statistic variance_last10
```
