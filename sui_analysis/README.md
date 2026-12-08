# Sui consensus DB analysis

Rust tool behind the Sui case study of the paper (block and reference overhead of Mysticeti consensus blocks). It reads a Sui consensus database from disk and, for every block, computes the block size, the number and size of references to the previous round, the overlap between consecutive rounds, the number and size of transactions, and the size of a roaring-bitmap encoding of the missing validators. It then prints mean, p1, p10, p50, p90, p99 and max over all blocks.

## Run

Needs a Rust toolchain and a Sui consensus DB (RocksDB or tidehunter, with a `blocks` and a `commits` column family) at `$HOME/Downloads/opt/sui/db/consensus_db/<epoch>`. The path is set in `main()` in `src/backdoor.rs`.

```bash
cargo run --release -- <epoch> <validator_set_size>
# the two epochs of the paper
cargo run --release -- 648 108
cargo run --release -- 1230 128
```

The database is not included, so this directory is for reading the code. It is independent of the Python code in the rest of the repository.
