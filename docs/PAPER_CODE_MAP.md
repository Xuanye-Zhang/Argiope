# Paper notation and implementation map

Code map for the paper *Argiope: Scalable and Accountable Robust Aggregation for Federated Learning without a Trusted Aggregator*.

This repository implements the resilience analysis (Section 4.3), the aggregation speed benchmark (Section 5.2) and a local CIFAR-10 simulator of the aggregation tree (Section 5.3). It does not implement the DAG consensus, random beacon, signatures, hash commitments or slashing of Sections 4.1, 4.5 and 4.6, or the Sui latency replay of Section 5.4.

| Paper concept | Paper symbol | Implementation |
| --- | --- | --- |
| Participants and global Byzantine bound | `N`, `f = floor((N-1)/3)` | `argiope/experiment.py:build_job` |
| Tree fan-outs (bottom-up) and depth | `m_1..m_d`, `d` | `argiope/tree.py:build_tree`, `argiope/execution.py:ArgiopeTreeProtocol.execute` |
| Node output `out(v) = F(out(c) : c in C(v))`, root `g_t` | `F`, `g_t` | `argiope/execution.py:ArgiopeTreeProtocol.execute` |
| Server update `w_t = w_{t-1} + eta g_t` | `eta = 1` | applied once at the root (`argiope/execution.py`), `tasks/fl/fl_task.py:apply_global_update` |
| Per-node fault threshold | `tau(m)`: Krum/Multi-Krum `floor((m-3)/2)`, NNM `floor((m-1)/2)` | `security/thresholds.py`, `argiope/execution.py:ArgiopeTreeProtocol._local_fs` |
| Single-node compromise | Eq. (1) `q_m(N, f)` | `security/resilience.py:single_node_compromise` |
| Round compromise probability | Eq. (2), Theorem 4.2, Table 2 | `security/resilience.py:round_compromise_probability`, `scripts/compute_resilience.py` |
| Deterministic resilience | Corollary 4.3 `f < prod(tau(m_l)+1)` | `security/resilience.py:deterministic_bound` |
| Monte Carlo cross-check of Eq. (2) | — | `security/tree_compromise.py:simulate_tree_compromise` |
| Krum score and single selected update | `n - tau - 2` nearest neighbors | `aggregation/krum.py:Krum._scores`, `Krum.aggregate` |
| Multi-Krum average of the `k` best scores | `k = n - tau - 2` by default | `aggregation/krum.py:MultiKrum.aggregate`; runner `--k` |
| Nearest-neighbor mixing, then trimmed mean | NNM+TM, both with `tau` | `aggregation/nnm.py`, `aggregation/trimmed_mean.py` |
| Pairwise distances over the full model state (incl. BatchNorm statistics) | `O(n^2 D)` | `aggregation/distance.py:pairwise_squared_l2` |
| Aggregation cost per node / level / critical path | Theorem 4.4 | `aggregation/work.py`, `utils/argiope_paper_matrix.py:distance_work` |
| Speed-up of tree over flat aggregation | Figure 3 (a)–(c) | `utils/speed_benchmark.py`, `scripts/benchmark_speed.py` (`--preset fig3a|fig3b|fig3c`) |
| New uniformly random leaf assignment every round | `pi_t` from a shared seed | `argiope/seeds.py:effective_tree_seed`, `argiope/tree.py:build_tree` |
| IID partition and malicious IDs, fixed for the run | — | `utils/argiope_paper_matrix.py:population`, `utils/argiope_resilience.py:population` |
| CIFAR-10 / ResNet-18 | Section 5.1 | `tasks/fl/cifarfed_task.py`, `models/resnet_cifar.py` |
| Trigger and backdoor loss | 5×3 at (3, 23), class 8; MGDA | `synthesizers/pattern_synthesizer.py`, `attack.py`, `losses/loss_functions.py` |
| Accuracy / ASR, "backdoored" criterion | last 10 rounds; ASR > 50% after round 30 | `training.py:test`, `scripts/summarize_cifar10.py` |
| Seeded parallel client training | `--workers` processes (default 15) | `argiope/seeding.py`, `utils/parallel_clients.py` |
| Full-round execution and records | 100 rounds | `scripts/run_cifar10.py`, `utils/argiope_runtime.py` |

`MultiKrum.m`, `aggregation_multi_krum_m`, `multi_krum_m` and the output metadata field `m` denote the Multi-Krum selection count **k**, not the fan-out **m**.

`--training-seed` is the random seed of a run. Keep `training.random_seed: 1` in custom YAML files.
