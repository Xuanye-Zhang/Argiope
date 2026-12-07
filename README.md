# Argiope: Scalable and Accountable Robust Aggregation for Federated Learning without a Trusted Aggregator

[![Paper: under review](https://img.shields.io/badge/paper-under%20review-lightgrey)](#paper) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](#license) [![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](#environment-setup)

This is the official code repository of the paper **"Argiope: Scalable and Accountable Robust Aggregation for Federated Learning without a Trusted Aggregator"** (under anonymous review).

**TL;DR:** Argiope runs a robust aggregation rule over a random tree of participants instead of over all `N` updates at once, cutting per-participant cost from `O(N²D)` to `O(m²D log_m N)`. This repository contains the resilience analysis (Section 4.3), the aggregation speed benchmark (Section 5.2) and the CIFAR-10 backdoor experiments (Section 5.3).

## What is in this repository

| Paper | What it shows | How to reproduce |
| --- | --- | --- |
| Eq. (1)–(2), Theorem 4.2, Corollary 4.3, **Table 2** | Exact probability that a round is compromised | `python scripts/compute_resilience.py` (CPU, seconds) |
| **Figure 3**, Theorem 4.4 | Speed-up of tree over flat Krum, Multi-Krum and NNM+TM | `python scripts/benchmark_speed.py --preset fig3a ...` |
| **Tables 4–5**, Figures 4–6 | Accuracy and attack success rate (ASR) of flat vs. tree Krum, Multi-Krum, NNM+TM and FedAvg | `python scripts/run_cifar10.py ...` then `python scripts/summarize_cifar10.py ...` |

**Not included:** the distributed protocol of Sections 4.1/4.5 (DAG consensus, random beacon, signatures, slashing) and the Sui mainnet latency replay of Section 5.4 / Table 6. The tree code is a **local, sequential simulator**: every node's output is computed once, as all correct participants of its subtree would compute it. See [docs/PAPER_CODE_MAP.md](docs/PAPER_CODE_MAP.md) for where each concept lives in the code.

## Environment Setup

Requires Python 3.11 or 3.12. Validated with PyTorch 2.5.1 and torchvision 0.20.1 (paper testbed: Linux, one NVIDIA H200, CUDA 12.1). Run all commands from the repository root.

```bash
conda create -n argiope python=3.11 -y
conda activate argiope
python -m pip install --upgrade pip
# NVIDIA GPU (CUDA 12.1 wheels):
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
# ...or CPU only:
# python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Run the tests (under a minute on CPU, no dataset needed):

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## 1. Resilience analysis (Table 2)

```bash
python scripts/compute_resilience.py                         # all trees of Table 2
python scripts/compute_resilience.py --tree 15x15 --f 70     # custom tree / adversary
python scripts/compute_resilience.py --csv table2.csv
```

Fan-outs are written bottom-up as in the paper (`9x25`: groups of 9 participants, 25 groups). By default `f = floor((N-1)/3)`. `security/resilience.py` evaluates Equation (2) exactly and matches every entry of Table 2 to the three printed digits; `security/tree_compromise.py` is an independent Monte Carlo cross-check.

## 2. Aggregation speed (Figure 3)

Each participant submits a synthetic benign float32 update of dimension `D`. Flat aggregation runs one rule over all `N` updates with `f = floor((N-1)/3)`; the tree runs the same rule at every node with `τ(m)` (and, for Multi-Krum, `k = m − τ(m) − 2`). The speed-up is the paper's metric: total time of all aggregations in the tree over the time of the flat aggregation. Input generation is not timed.

```bash
# (a) m x m trees, ResNet-18 updates (D = 11,183,562): Krum, Multi-Krum, NNM+TM
python scripts/benchmark_speed.py --preset fig3a --device cuda --output speed-fig3a
# (b) depth 2-4 with fan-out 15, 4 KiB model: Krum, NNM+TM
python scripts/benchmark_speed.py --preset fig3b --device cuda --output speed-fig3b
# (c) m x m trees up to m = 99, 4 KiB model: Krum, NNM+TM
python scripts/benchmark_speed.py --preset fig3c --device cuda --output speed-fig3c

# Custom trees, rules and dimension; --check-only prints memory estimates without running
python scripts/benchmark_speed.py --tree 15x15 --tree 21x21 --methods krum multi-krum nnm-tm \
  --dimension 11183562 --device cuda --check-only
```

Each case runs one warm-up and 5 timed repetitions (`--warmup`, `--repetitions`); the median is reported. Results are appended to `<output>/results.jsonl`, finished cases are skipped when the command is rerun, and `<output>/speedups.csv` lists per tree: flat and tree time, the speed-up, the speed-up of a single participant (time of the aggregations on one leaf-to-root path) and the reduction in pairwise distances. Cases whose memory estimate exceeds 80% of the free memory (or `--memory-limit-gib`) are skipped; flat NNM+TM with ResNet-18 updates needs a large GPU or host memory (about 76 GiB at `N = 225`). Compare times only within one device and thread setting.

## 3. CIFAR-10 backdoor experiments

### Data

The runner downloads and verifies CIFAR-10 with `torchvision` (≈170 MB) into `--data-dir` before training starts. Choose a writable directory **outside** this repository. Without internet access, place `cifar-10-python.tar.gz` from <https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz> in that directory; it is verified and extracted automatically.

### Quick check (one round)

```bash
python scripts/run_cifar10.py \
  --size 5 --structure tree --method multi-krum --attack \
  --device cpu --distance-device cpu --smoke --workers 4 \
  --data-dir "$HOME/argiope-data" \
  --output "$HOME/argiope-runs/tree-smoke"
```

`--smoke` runs one round with one mini-batch per client and local epoch; it checks the pipeline and is not a result. Clients train in `--workers` processes (default 15, 2 CPU threads each); the results do not depend on this number. Before training the runner compares a memory estimate, including `--worker-host-headroom-gib` (default 48) and `--worker-gpu-headroom-gib` (default 40), with the free memory and aborts if it does not fit; with `--smoke` it only warns. Use `--resource-check warn` or smaller headroom values on smaller machines.

### Paper experiments

Each call runs one treatment for 100 rounds. `--size S` gives `N = S²` participants and, with `--structure tree`, an `S × S` tree. Settings follow Section 5.1: ResNet-18, IID partition, `f = floor((N-1)/3)` malicious participants, 2 local epochs of SGD (lr 0.1, momentum 0.9, weight decay 5e-4, batch 64), server learning rate 1, a 5×3 trigger at (3, 23) relabelled to class 8 on every sample of malicious batches, balanced with MGDA and submitted without scaling. These are the defaults; run `python scripts/run_cifar10.py --help` for all options.

```bash
# Table 5, N = 225 (15x15), NNM with trimmed mean, flat and tree, three random seeds
for seed in 1 2 3; do
  for structure in flat tree; do
    python scripts/run_cifar10.py --size 15 --structure $structure --method nnm-tm --attack \
      --training-seed $seed --data-dir "$HOME/argiope-data" \
      --output "$HOME/argiope-runs/n225-$structure-nnm-tm-seed$seed"
  done
done

# Other rows: --size 9|11|13|15|17, --method multi-krum|nnm-tm, --attack or --no-attack
# Table 4: --method krum (flat and tree) and --method fedavg --structure flat (--attack / --no-attack)

python scripts/summarize_cifar10.py "$HOME"/argiope-runs/n225-*-seed* --csv table5_n225.csv
```

The summary reports, per run, clean accuracy and ASR averaged over the last 10 rounds and whether the ASR exceeded 50% in any round after round 30 (the "backdoored" criterion of Table 5). ASR is the share of triggered test images classified as the target class, so a model without backdoor scores about 10%; the ASR on non-target images only is also recorded (`triggered_predictions.non_target_asr_pct` in `round_metrics.jsonl`).

**Options worth knowing.**
- `--training-seed`: the random seed of a run.
- `--k`: Multi-Krum selection count; default `k = n − τ − 2` (`N − f − 2` flat, `m − τ(m) − 2` per tree node), as in the paper.
- `--tree-seed` (default 1234): seeds the random assignment of participants to leaves, which is redrawn every round.
- `--workers` (default 15): number of client training processes.
- `--device cuda --distance-device cuda` (defaults): train and compute pairwise distances on the GPU.
- A YAML file can replace the command line: copy [configs/cifar10.yaml](configs/cifar10.yaml), fill in the `run` section and pass `--config my.yaml`; explicit CLI flags take precedence.

### Outputs

Each run writes into its own new `--output` directory (refused if it exists or lies inside this repository):

```text
<output>/
├── manifest.json, generated_config.yaml, populations/
└── jobs/<run-id>/
    ├── round_metrics.jsonl          # one row per round: accuracy, ASR, losses, work counters, timings
    ├── node_trace.jsonl             # per tree node: inputs, local bound, selections (Krum / Multi-Krum)
    ├── participant_placement.jsonl  # leaf assignment of every round (tree runs)
    ├── tensorboard/                 # tensorboard --logdir <output>
    ├── runtime_manifest.json        # environment, dataset and model digests, resource estimate
    └── completion.json              # checksums written after the last round
```

No model checkpoints are saved. An interrupted run cannot be resumed; start again with a new output directory. Results can differ numerically across hardware and software versions.

## Repository Layout

- `security/`: thresholds `τ(m)`, exact resilience (Eq. 1–2) and Monte Carlo cross-check.
- `aggregation/`: Krum, Multi-Krum, NNM, trimmed mean, median and FedAvg over detached model deltas.
- `argiope/`: tree construction, per-round seeding and sequential tree execution.
- `protocol/`, `attacks/aggregator/`: flat protocols and optional malicious-aggregator models (not used in the paper's experiments).
- `tasks/`, `models/`, `synthesizers/`, `losses/`, `attack.py`, `helper.py`, `training.py`: CIFAR-10 federated training, ResNet-18 and the backdoor attack.
- `utils/`: speed benchmark, CIFAR-10 runner runtime, parallel client training and per-round diagnostics.
- `scripts/`, `configs/`, `tests/`: entry points, default settings and tests.

## Paper

*Argiope: Scalable and Accountable Robust Aggregation for Federated Learning without a Trusted Aggregator.* Under anonymous review; the citation will be added after the review process.

## License

MIT, see [LICENSE](LICENSE).
