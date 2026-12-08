# Where things are

Rough map from the paper to the code. Only the parts released here: the resilience analysis (Sec. 4.3), the speed benchmark (Sec. 5.2) and the CIFAR-10 experiments (Sec. 5.3).

| Paper | Code |
| --- | --- |
| Tree construction, node outputs, root update | `argiope/tree.py`, `argiope/execution.py` |
| Node threshold τ(m) | `security/thresholds.py` |
| Eq. (1)-(2), Theorem 4.2, Corollary 4.3, Table 2 | `security/resilience.py`, `scripts/compute_resilience.py` |
| Monte Carlo check of Eq. (2) | `security/tree_compromise.py` |
| Krum, Multi-Krum | `aggregation/krum.py` |
| NNM + trimmed mean | `aggregation/nnm.py`, `aggregation/trimmed_mean.py` |
| Pairwise distances and cost counts (Theorem 4.4) | `aggregation/distance.py`, `aggregation/work.py` |
| Figure 3 | `utils/speed_benchmark.py`, `scripts/benchmark_speed.py` |
| Random leaf assignment per round | `argiope/seeds.py`, `argiope/tree.py` |
| CIFAR-10, ResNet-18 | `tasks/fl/cifarfed_task.py`, `models/resnet_cifar.py` |
| Backdoor trigger and loss | `synthesizers/pattern_synthesizer.py`, `attack.py`, `losses/loss_functions.py` |
| Accuracy / ASR summary | `scripts/summarize_cifar10.py` |
| Sui consensus block statistics | `sui_analysis/` |
| Training loop, parallel clients | `scripts/run_cifar10.py`, `utils/argiope_runtime.py`, `utils/parallel_clients.py` |

In the code, `m` on `MultiKrum` (and `multi_krum_m`, `aggregation_multi_krum_m`) is the Multi-Krum selection count k, not the fan-out m.

The DAG consensus, random beacon, signatures and slashing (Sec. 4.1, 4.5, 4.6) and the Sui latency replay (Sec. 5.4) are not in this repository; `sui_analysis/` only has the block statistics tool.
