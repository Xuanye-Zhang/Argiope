# Argiope: Scalable and Accountable Robust Aggregation for Federated Learning without a Trusted Aggregator

This repository contains the code for our paper "Argiope: Scalable and Accountable Robust Aggregation for Federated Learning without a Trusted Aggregator" (under anonymous review).

Argiope runs a robust aggregation rule (Krum, Multi-Krum, NNM with trimmed mean) over a random tree of participants instead of over all N updates at once. The code here covers the resilience computation, the aggregation speed benchmark and the CIFAR-10 backdoor experiments. The tree is simulated locally and sequentially. The distributed protocol itself (consensus, random beacon, signatures) is not part of this release. `sui_analysis/` is a separate Rust script for the Sui case study: it replays the aggregation schedule on the blocks and commits recorded in a real Sui (Mysticeti) consensus database and measures how long aggregations take to complete. Running it requires the full database, which is over 280 GB and too large to share, so the script is included for reference only. It is independent of the Python code.

## Installation

Python 3.11 or 3.12. We used PyTorch 2.5.1 and torchvision 0.20.1.

```bash
conda create -n argiope python=3.11 -y
conda activate argiope
# GPU (CUDA 12.1); for CPU only use https://download.pytorch.org/whl/cpu
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Run the tests with `pip install -r requirements-dev.txt && python -m pytest -q`. They run on CPU and need no dataset.

## Resilience

Probability that a round is compromised for a given tree and adversary size (Table 2):

```bash
python scripts/compute_resilience.py                         # all trees in Table 2
python scripts/compute_resilience.py --tree 15x15 --f 70     # one tree
```

Trees are written bottom-up, so `9x25` means groups of 9 participants and 25 groups. `f` defaults to `floor((N-1)/3)`.

## Speed benchmark

Synthetic float32 updates, flat aggregation against the tree, for `krum`, `multi-krum` and `nnm-tm`:

```bash
python scripts/benchmark_speed.py --preset fig3a --device cuda --output speed-fig3a
python scripts/benchmark_speed.py --preset fig3b --device cuda --output speed-fig3b
python scripts/benchmark_speed.py --preset fig3c --device cuda --output speed-fig3c

# your own trees, rules and update size (add --check-only to just print memory estimates)
python scripts/benchmark_speed.py --tree 15x15 --tree 21x21 --methods krum nnm-tm \
  --dimension 11183562 --device cuda --output speed-custom
```

`fig3a` uses ResNet-18 sized updates (11,183,562 values), `fig3b` and `fig3c` use 1,024 values. Each case runs 1 warm-up and 5 timed repetitions and the median is reported. Results go to `<output>/results.jsonl` and `<output>/speedups.csv`; rerunning the command skips finished cases. Cases that do not fit in memory are skipped, and flat NNM+TM on ResNet-18 updates needs a lot of it (about 76 GiB at N = 225). Only compare timings taken on the same device.

## CIFAR-10 experiments

CIFAR-10 is downloaded by `torchvision` into `--data-dir`. Pick a directory outside the repository. If the machine is offline, put `cifar-10-python.tar.gz` there yourself.

Quick check, one round on CPU:

```bash
python scripts/run_cifar10.py --size 5 --structure tree --method multi-krum --attack \
  --device cpu --distance-device cpu --smoke --workers 4 \
  --data-dir ~/argiope-data --output ~/argiope-runs/smoke
```

One full run (100 rounds). `--size S` means N = S² participants and, for `--structure tree`, an S x S tree:

```bash
python scripts/run_cifar10.py --size 15 --structure tree --method nnm-tm --attack \
  --training-seed 1 --data-dir ~/argiope-data --output ~/argiope-runs/n225-tree-nnm-tm-seed1
```

Use `--structure flat` for the flat baseline, `--method krum|multi-krum|nnm-tm|fedavg`, and drop `--attack` for clean runs. Sizes 9, 11, 13, 15 and 17 were used in the paper. Training settings follow the paper (ResNet-18, IID split, f = floor((N-1)/3) malicious clients, 2 local epochs, SGD with lr 0.1) and are the defaults; see `--help` for the rest. Defaults can also be set in a YAML file, see `configs/cifar10.yaml`, and passed with `--config`.

Summarize finished runs:

```bash
python scripts/summarize_cifar10.py ~/argiope-runs/n225-* --csv summary.csv
```

This gives clean accuracy and attack success rate (averaged over the last 10 rounds) per run.

A few options:

- `--training-seed` sets the random seed of a run.
- `--workers` is the number of client training processes (default 15, 2 CPU threads each). Results do not depend on it.
- `--k` is the Multi-Krum selection count. By default it is n - f - 2 (per node in the tree).
- `--tree-seed` seeds the random assignment of participants to leaves, redrawn every round.
- Before training, the runner estimates memory and stops if the estimate does not fit. This includes headroom for the worker processes (`--worker-host-headroom-gib`, `--worker-gpu-headroom-gib`). On a smaller machine use `--resource-check warn` or lower the headroom values.

Each run writes to a fresh `--output` directory: `round_metrics.jsonl` (per-round accuracy, ASR, timings), `node_trace.jsonl` (per tree node), TensorBoard logs and a manifest. No checkpoints are saved and an interrupted run cannot be resumed.

## Code layout

- `security/`: node thresholds and the exact resilience computation
- `aggregation/`: Krum, Multi-Krum, NNM, trimmed mean, median, FedAvg
- `argiope/`: tree construction and tree execution
- `tasks/`, `models/`, `synthesizers/`, `losses/`, `attack.py`, `helper.py`, `training.py`: CIFAR-10 federated training and the backdoor attack
- `utils/`: speed benchmark, run utilities, parallel client training
- `scripts/`, `configs/`, `tests/`
- `sui_analysis/`: Rust tool for the Sui case study

## Citation

The citation will be added after the review.

## License

MIT, see [LICENSE](LICENSE).
