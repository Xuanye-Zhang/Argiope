use std::collections::{HashMap, HashSet};
use rocksdb::{Options, DB};
use statrs::statistics::{Data, Distribution, Max, OrderStatistics};
use std::env;
use std::path::PathBuf;
use std::sync::{Arc};
use std::time::Instant;
use async_channel::Sender;
use tidehunter;
use tidehunter::config::Config;
use tidehunter::db::{Db};
use tidehunter::metrics::Metrics;

use consensus_stats::datatypes::*;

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

fn load_from_path(db_path: PathBuf, task_sender: Sender<Vec<u8>>, commit_sender: Sender<Vec<u8>>) {
    tokio::task::spawn_blocking( move || {
        let mut opts = Options::default();
        opts.create_if_missing(false);

        if let Ok(cf_names) = DB::list_cf(&opts, &db_path) {
            if let Ok(db) = DB::open_cf(&opts, &db_path, &cf_names) {
                if let Some(cf) = db.cf_handle("blocks") {
                    let db = &db;
                    std::thread::scope(|s| {
                        s.spawn(move || {
                            if let Some(commits_cf) = db.cf_handle("commits") {
                                for item in db.iterator_cf(commits_cf, rocksdb::IteratorMode::Start) {
                                    match item {
                                        Ok((_key, value)) => {
                                            if commit_sender.send_blocking(value.to_vec()).is_err() {
                                                break;
                                            }
                                        }
                                        Err(e) => {
                                            eprintln!("RocksDB commits iterator error: {}", e);
                                            break;
                                        }
                                    }
                                }
                            }
                        });
                        for item in db.iterator_cf(cf, rocksdb::IteratorMode::Start) {
                            let (_key, value) = match item {
                                Ok(kv) => kv,
                                Err(e) => {
                                    eprintln!("RocksDB iterator error: {}", e);
                                    break;
                                }
                            };
                            let _ = task_sender.send_blocking(value.to_vec());
                        }
                        drop(task_sender);
                    });
                    return;
                }
            }
        }

        eprintln!("RocksDB read failed, trying tidehunter...");

        match Db::load_key_shape(&db_path) {
            Ok(key_shape) => {
                match Db::open(&db_path, key_shape, Arc::new(Config::default()), Metrics::new()) {
                    Ok(db) => {
                        if let Some(ks) = db.try_ks("blocks") {
                            let db = &db;
                            std::thread::scope(|s| {
                                s.spawn(move || {
                                    if let Some(commits_ks) = db.try_ks("commits") {
                                        let mut iter = db.iterator(commits_ks);
                                        while let Some(entry) = iter.next() {
                                            match entry {
                                                Ok((_key, value)) => {
                                                    if commit_sender.send_blocking(value.to_vec()).is_err() {
                                                        break;
                                                    }
                                                }
                                                Err(e) => {
                                                    eprintln!("[warn] commit load failed with {:?}", e);
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                });
                                let mut iter = db.iterator(ks);

                                while let Some(entry) = iter.next() {
                                    match entry {
                                        Ok((key, value)) => {
                                            let _ = task_sender.send_blocking(value.to_vec());
                                        }
                                        Err(e) => {
                                            eprintln!("[warn] entry load failed with {:?}", e);
                                            break;
                                        }
                                    }
                                }
                                drop(task_sender);
                            });
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    });
}

/// An author goes on the exclusion list once none of its blocks was committed in the last EXCLUDE_AFTER_ROUNDS rounds
const EXCLUDE_AFTER_ROUNDS: u32 = 3;
/// Required rounds to make a decision (on avg)
const COMMIT_KNOWN_AFTER: u32 = 3;
/// Exclude Certain Stragglers to see more optimistic performance.
const STRAGGLERS: &[usize] =  &[46, 7, 81, 78, 109, 106, 60, 79, 26, 112];

#[tokio::main]
async fn main() {
    let args: Vec<String> = env::args().collect();
    let slot: usize = args.get(1).unwrap().parse().unwrap();
    let size: usize = args.get(2).unwrap().parse().unwrap();

    let db_path = env::home_dir()
        .unwrap()
        .as_path()
        .join(format!("Downloads/opt/sui/db/consensus_db/{slot}")); // 648(108) 1230(128)

    let start_time = Instant::now();

    let (load_task_sender, load_task_receiver) = async_channel::bounded(10000);
    let (commit_sender, commit_receiver) = async_channel::bounded(10000);
    load_from_path(db_path, load_task_sender, commit_sender);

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

    // For every block still in the window: the highest progress of each author anywhere in its causal history (what the block's author knows when making it).
    let mut views: HashMap<u32, HashMap<AuthorityIndex, Vec<usize>>> = HashMap::new();

    let setting = [16,8,1];

    // Mapping of AuthorityIndex to ProgressId
    let mut progress: Vec<usize> = vec![0; size];
    let mut snapshot: HashMap<u32, Vec<usize>> = HashMap::new();

    /// Rounds of snapshots and views kept in memory.
    const WINDOW: u32 = 100;

    // Number of times we're missing Phase 0 votes which is blocking progress by validator id.
    let mut blockers: HashMap<usize, usize> = HashMap::new();
    // Round at which each author entered its current phase, and per phase total rounds spent and the number of completions. Plus commits seen per round.
    let mut phase_start: Vec<u32> = vec![0; size];
    let mut rounds_in_phase = vec![0u64; setting.len()];
    let mut completions = vec![0u64; setting.len()];
    let mut commits_seen = 0u64;
    // Re-syncs through the 2f+1 stage, and the steps they skipped.
    let (mut synced, mut skipped_steps) = (0usize, 0usize);
    // Aggregation latency: aggregation k is done at the block where the 2f+1-th author completes
    // it (its last stage); per aggregation, the round and block timestamp of that point.
    let mut completed_by: HashMap<usize, usize> = HashMap::new();
    let mut decided_at: Vec<(u32, u64)> = Vec::new();
    // First and last block (round, timestamp) seen, for the overall round rate.
    let (mut first_block, mut last_block): (Option<(u32, u64)>, (u32, u64)) = (None, (0, 0));

    // Exclusion list from Mysticeti's own commits (the exact finality).
    let mut excluded: HashSet<usize> = STRAGGLERS.iter().copied().collect();
    // Leader round of the last commit that included a block of each author.
    let mut last_committed: Vec<u32> = vec![0; size];
    // The next commit not applied yet: (leader round, authors of its blocks).
    let mut next_commit: Option<(u32, HashSet<usize>)> = None;

    while let Ok(value) = parse_task_receiver.recv().await {
        let (round, author_idx, ancestors, _, timestamp, _) = common_fields(&value.inner);

        let author = author_idx as usize;
        first_block.get_or_insert((round, timestamp));
        last_block = last_block.max((round, timestamp));

        // Apply every commit known by this round. A commit is known at its decision round (leader round + 2, wave length 3) and applies from the round after, never retroactively.
        loop {
            if next_commit.is_none() {
                next_commit = match commit_receiver.recv().await {
                    Ok(bytes) => match parse_commit_value(&bytes) {
                        Ok(Commit::V1(c)) => Some((c.leader.round, c.blocks.iter().map(|b| b.author as usize).collect())),
                        Err(e) => {
                            eprintln!("[warn] failed to decode commit ({} bytes) {}", bytes.len(), e);
                            continue;
                        }
                    },
                    Err(_) => break, // no more commits
                };
            }
            match next_commit.take() {
                Some((leader_round, authors)) if leader_round + COMMIT_KNOWN_AFTER <= round => {
                    commits_seen += 1;
                    for &a in &authors {
                        last_committed[a] = leader_round;
                    }
                    excluded = (0..size)
                        .filter(|&a| leader_round >= last_committed[a] + EXCLUDE_AFTER_ROUNDS || STRAGGLERS.contains(&a))
                        .collect();
                }
                pending => {
                    next_commit = pending;
                    break;
                }
            }
        }

        snapshot.entry(round).or_insert_with(|| progress.iter().map(|v| v).collect());

        // For each author, the highest progress shown by any of its blocks in this block's causal history. An ancestor shows the progress its author had
        // right after making it (the snapshot taken after its round); everything further back comes from the ancestors' own views.
        let mut view = vec![0usize; size];
        for br in ancestors {
            let a = br.author as usize;
            if let Some(s) = snapshot.get(&(br.round + 1)) {
                view[a] = view[a].max(s[a]);
            }
            if let Some(v) = views.get(&br.round).and_then(|m| m.get(&br.author)) {
                for (x, &p) in v.iter().enumerate() {
                    view[x] = view[x].max(p);
                }
            }
        }

        // Re-sync through the 2f+1 stage: once 2f+1 authors (as seen in my causal history) have finished an aggregation, that aggregation is decided, so an author still behind it skips to the start of the next one instead of replaying the steps it missed.
        let quorum = 2 * ((size - 1) / 3) + 1;
        {
            let mut seen = view.clone();
            seen.sort_unstable_by(|x, y| y.cmp(x));
            let decided = seen[quorum - 1] / setting.len() * setting.len();
            if progress[author] < decided {
                synced += 1;
                skipped_steps += decided - progress[author];
                progress[author] = decided;
                phase_start[author] = round;
            }
        }

        let my_progress = progress[author].clone();

        // Get the author progress id.
        let phase = my_progress % setting.len();
        let mut matching_set = HashSet::new();

        let mut multiplier = 1usize;
        for i in 0..phase {
            multiplier = multiplier * setting[i];
        }
        let parent_width = multiplier * setting[phase];

        let range_start = (author / parent_width) * parent_width;
        let range_end = range_start + parent_width;

        // Members (or child groups) I can see at my progress or beyond, anywhere in my causal history.
        for a in (range_start..range_end.min(size)).filter(|&a| view[a] >= my_progress && !excluded.contains(&a)) {
            matching_set.insert(if phase == setting.len() - 1 { a } else { a / multiplier });
        }

        // All I need: every non-excluded member (phase 0) or every child group with at least one non-excluded member (higher phases) in my range and the top phase needs a BFT quorum.
        let need = if phase == setting.len() - 1 {
            2 * ((size - 1) / 3) + 1
        } else {
            (range_start..range_end.min(size))
                .filter(|a| !excluded.contains(a))
                .map(|a| a / multiplier)
                .collect::<HashSet<_>>()
                .len()
        };
        if matching_set.len() >= need {
            rounds_in_phase[phase] += (round - phase_start[author]) as u64;
            completions[phase] += 1;
            phase_start[author] = round;
            progress[author] = progress[author] + 1;
            if phase == setting.len() - 1 {
                let aggregation = my_progress / setting.len();
                let done = completed_by.entry(aggregation).or_insert(0);
                *done += 1;
                if *done == quorum {
                    decided_at.push((round, timestamp));
                    completed_by.remove(&aggregation);
                }
            }
        } else {
            if phase == 0 {
                for a in (range_start..range_end.min(size)).filter(|a| !excluded.contains(a) && !matching_set.contains(a)) {
                    *blockers.entry(a).or_insert(0) += 1;
                }
            }
        }

        views.entry(round).or_default().insert(author_idx, view);
        if round > WINDOW {
            views.remove(&(round - WINDOW));
            snapshot.remove(&(round - WINDOW));
        }
    }

    let elapsed = start_time.elapsed();

    let mut sum = 0;
    let len = progress.len();

    for prog in progress {
        sum+= prog;
    }

    println!("elapsed: {:.2?} avg: {}", elapsed, sum/len);

    let per_phase: Vec<String> = (0..setting.len())
        .map(|p| format!("{:.2}", rounds_in_phase[p] as f64 / completions[p].max(1) as f64))
        .collect();
    println!("avg rounds per phase: {per_phase:?}");
    println!("re-syncs: {synced}, steps skipped: {skipped_steps}");
    if let Some((r0, t0)) = first_block {
        let (r1, t1) = last_block;
        println!("rounds {r0}..{r1} in {:.1}s: {:.2} rounds/s",
                 (t1 - t0) as f64 / 1000.0, (r1 - r0) as f64 / ((t1 - t0) as f64 / 1000.0).max(1e-9));
    }
    if decided_at.len() > 1 {
        let rounds: Vec<f64> = decided_at.windows(2).map(|w| (w[1].0 - w[0].0) as f64).collect();
        let millis: Vec<f64> = decided_at.windows(2).map(|w| w[1].1.saturating_sub(w[0].1) as f64).collect();
        let (mean, p1, p10, p50, p90, p99, max) = stats_summary(&rounds);
        println!("{} aggregations decided (2f+1 completed). Between consecutive ones:", decided_at.len());
        println!("  rounds: mean {mean:.2}  p1 {p1:.0}  p10 {p10:.0}  p50 {p50:.0}  p90 {p90:.0}  p99 {p99:.0}  max {max:.0}");
        let (mean, p1, p10, p50, p90, p99, max) = stats_summary(&millis);
        println!("  ms:     mean {mean:.0}  p1 {p1:.0}  p10 {p10:.0}  p50 {p50:.0}  p90 {p90:.0}  p99 {p99:.0}  max {max:.0}");
    }

    let mut top: Vec<_> = blockers.into_iter().collect();
    top.sort_by(|x, y| y.1.cmp(&x.1));
    println!("blockers (author, times missing): {:?}", &top[..top.len().min(10)]);
    println!();


    std::process::exit(0);
}
