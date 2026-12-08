use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use rocksdb::{Options, DB};
use statrs::statistics::{Data, Distribution, Max, OrderStatistics};
use std::env;
use std::path::PathBuf;
use std::sync::{Arc};
use std::time::Instant;
use tidehunter;
use tidehunter::config::Config;
use tidehunter::db::{Db};
use tidehunter::metrics::Metrics;

use consensus_stats::datatypes::*;
use consensus_stats::utils::load_from_path;

fn stats_summary(xs: &[f64]) -> (f64, f64, f64, f64, f64, f64, f64) {
    let mut data = Data::new(xs.to_vec());
    let mean = data.mean().unwrap_or(f64::NAN);
    let p1 = data.percentile(1);
    let p10 = data.percentile(10);
    let p50 = data.percentile(50);
    let p90 = data.percentile(90);
    let p99 = data.percentile(99);
    let max = data.max();
    (mean, p1, p10, p50, p90, p99, max)
}



/// An author goes on the exclusion list once it is missing from this many consecutive commits
/// (1 = the literal rule: missing from the last commit).
const COMMIT_WINDOW: usize = 1;

/// Calls f on every value of a column family (RocksDB, read-only, or else tidehunter).
fn for_each_value(db_path: &PathBuf, cf_name: &str, mut f: impl FnMut(&[u8])) {
    let opts = Options::default();
    if let Ok(cf_names) = DB::list_cf(&opts, db_path) {
        if let Ok(db) = DB::open_cf_for_read_only(&opts, db_path, &cf_names, false) {
            if let Some(cf) = db.cf_handle(cf_name) {
                for item in db.iterator_cf(cf, rocksdb::IteratorMode::Start) {
                    match item {
                        Ok((_key, value)) => f(&value[..]),
                        Err(e) => {
                            eprintln!("RocksDB iterator error: {}", e);
                            break;
                        }
                    }
                }
                return;
            }
        }
    }
    eprintln!("RocksDB read of {cf_name} failed, trying tidehunter...");
    if let Ok(key_shape) = Db::load_key_shape(db_path) {
        if let Ok(db) = Db::open(db_path, key_shape, Arc::new(Config::default()), Metrics::new()) {
            if let Some(ks) = db.try_ks(cf_name) {
                let mut iter = db.iterator(ks);
                while let Some(entry) = iter.next() {
                    match entry {
                        Ok((_key, value)) => f(&value[..]),
                        Err(e) => {
                            eprintln!("[warn] entry load failed with {:?}", e);
                            break;
                        }
                    }
                }
            }
        }
    }
}

fn load_exclusions(db_path: &PathBuf, size: usize) -> BTreeMap<u32, HashSet<usize>> {
    let mut exclusions = BTreeMap::from([(0, HashSet::new())]);
    let mut recent: VecDeque<HashSet<usize>> = VecDeque::new();
    let mut current: HashSet<usize> = HashSet::new();
    let (mut commits, mut last_index) = (0usize, 0u32);
    for_each_value(db_path, "commits", |value| {
        let Commit::V1(commit) = match parse_commit_value(value) {
            Ok(commit) => commit,
            Err(e) => {
                eprintln!("[warn] failed to decode commit ({} bytes) {}", value.len(), e);
                return;
            }
        };
        let (index, leader_round) = (commit.index, commit.leader.round);
        let authors = commit.blocks.iter().map(|b| b.author as usize);
        if commits > 0 && index != last_index + 1 {
            eprintln!("[warn] commit index jumps from {last_index} to {index}");
        }
        (commits, last_index) = (commits + 1, index);
        recent.push_back(authors.collect());
        if recent.len() > COMMIT_WINDOW {
            recent.pop_front();
        }
        let excluded: HashSet<usize> = (0..size).filter(|a| recent.iter().all(|c| !c.contains(a))).collect();
        if excluded != current {
            exclusions.insert(leader_round + 3, excluded.clone());
            current = excluded;
        }
    });
    println!("{commits} commits, last index {last_index}, exclusion list changed {} times", exclusions.len() - 1);
    exclusions
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = env::args().collect();
    println!("all args: {:?}", args);
    let slot: usize = args.get(1).unwrap().parse().unwrap();
    let size: usize = args.get(2).unwrap().parse().unwrap();

    let db_path = env::home_dir()
        .unwrap()
        .as_path()
        .join(format!("Downloads/opt/sui/db/consensus_db/{slot}")); // 648(108) 1230(128)

    let max_round: u32 = 1_000_000;

    // Read before the block loader opens the db.
    let exclusions = load_exclusions(&db_path, size);

    let start_time = Instant::now();

    let (load_task_sender, load_task_receiver) = async_channel::bounded(10000);
    load_from_path(db_path, load_task_sender);

    let (parse_task_sender, parse_task_receiver) = async_channel::bounded(10000);

    let task_receiver = load_task_receiver.clone();
    tokio::spawn(async move {
        while let Ok(value) = task_receiver.recv().await {
            match parse_block_value(&value) {
                Ok(signed) => {
                    let _ = parse_task_sender.send(signed).await;
                }
                Err(e) => {
                    eprintln!(
                        "[warn] failed to decode block value ({} bytes) {}",
                        value.len(),
                        e
                    );
                }
            }
        }
    });

    let mut dag: HashMap<u32, HashMap<AuthorityIndex, SignedBlock>> = HashMap::new();

    let setting = [16,8,1];

    let mut progress: Vec<(usize, HashSet<AuthorityIndex>)> = Vec::with_capacity(size);
    for i in 0..size {
        progress.push((0, HashSet::new()));
    }

    let mut snapshot: HashMap<u32, Vec<usize>> = HashMap::new();

    const MAX_DEPTH: u32 = 5;

    while let Ok(value) = parse_task_receiver.recv().await {
        let (round, author_idx, ancestors, _, timestamp, _) = common_fields(&value.inner);

        let author = author_idx as usize;
        let excluded = exclusions.range(..=round).next_back().map(|(_, s)| s).unwrap();

        let (my_progress, matching_set) = progress[author].clone();

        // Get the author progress id.
        let phase = my_progress % setting.len();

        snapshot.entry(round).or_insert_with(|| progress.iter().map(|v| v.0).collect());
        let prev_round_snapshot = if round > 0 {
            snapshot.get(&(round - 1)).cloned().unwrap_or_else(|| vec![0; size])
        } else {
            vec![0; size]
        };

        let mut matching_set = HashSet::new();

        let mut multiplier = 1usize;
        for i in 0..phase {
            multiplier = multiplier * setting[i];
        }
        let parent_width = multiplier * setting[phase];

        let range_start = (author / parent_width) * parent_width;
        let range_end = range_start + parent_width;

        for block_ref in ancestors {
            let a = block_ref.author as usize;
            if prev_round_snapshot[a] >= my_progress && a >= range_start && a < range_end && !excluded.contains(&a) {
                matching_set.insert(if phase == setting.len() - 1 { a } else { a / multiplier });
            }
        }

        // All I need: every non-excluded member (phase 0) or every child group with at least one non-excluded member (higher phases) in my range and the top phase needs a BFT quorum of all.
        let need = if phase == setting.len() - 1 {
            2 * ((size - 1) / 3) + 1
        } else {
            (range_start..range_end.min(size))
                .filter(|a| !excluded.contains(a))
                .map(|a| a / multiplier)
                .collect::<HashSet<_>>()
                .len()
        };
        if matching_set.len() < need {
            // Bounded recursive walk back through the dag for in-range neighbors we missed.
            let mut visited: HashSet<(u32, usize)> = HashSet::new();
            let mut stack: Vec<(Round, usize, u32)> = ancestors
                .iter()
                .map(|br| (br.round, br.author as usize, 1))
                .collect();
            while let Some((cr, ca, d)) = stack.pop() {
                if d > MAX_DEPTH || !visited.insert((cr, ca)) {
                    continue;
                }

                let snap = match snapshot.get(&cr) {
                    Some(s) => s,
                    None => continue
                };
                if snap[ca] < my_progress {
                    continue;
                }
                if ca >= range_start && ca < range_end && !excluded.contains(&ca) {
                    matching_set.insert(if phase == setting.len() - 1 { ca } else { ca / multiplier });
                }
                if let Some(block) = dag.get(&cr).and_then(|m| m.get(&(ca as u32))) {
                    let (_, _, anc2, _, _, _) = common_fields(&block.inner);
                    for br in anc2 {
                        stack.push((br.round, br.author as usize, d + 1));
                    }
                }
            }
        }

        if matching_set.len() >= need {
            progress[author].0 = progress[author].0 + 1;
        }

        dag.entry(round).or_default().insert(author_idx, value);
        if round > 10 {
            dag.remove(&(round - 10));
            snapshot.remove(&(round - 10));
        }
    }

    let elapsed = start_time.elapsed();

    let mut sum = 0;
    let len = progress.len();

    for (prog, set) in progress {
        sum+= prog;
    }

    println!("elapsed: {:.2?} avg: {}", elapsed, sum/len);
    println!();


    std::process::exit(0);
}