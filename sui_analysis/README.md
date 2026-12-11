# Sui consensus DB replay

Rust script for the Sui case study of the paper. It reads the blocks and commits stored in a Sui (Mysticeti) consensus database and replays the aggregation schedule on them: every validator advances through the aggregation phases (groups of 16, then 8, then the final 2f+1 quorum) as it sees enough members of its group in its causal history. Validators that stopped being committed are excluded, as are a fixed list of stragglers. The script prints the average rounds per phase, the number of re-syncs, the round rate, and the number of rounds and milliseconds between consecutive completed aggregations (mean, p1, p10, p50, p90, p99, max).

## Run

Needs a Rust toolchain and the consensus database (RocksDB or tidehunter, with `blocks` and `commits` column families) at `$HOME/Downloads/opt/sui/db/consensus_db/<epoch>`. The path is set in `main()` in `src/backdoor.rs`.

```bash
cargo run --release -- <epoch> <validator_set_size>
# the two epochs of the paper
cargo run --release -- 648 108
cargo run --release -- 1230 128
```

The full database is over 280 GB and too large to share, so this directory is included for reading the code. It is independent of the Python code in the rest of the repository.
