#!/usr/bin/env python3
"""Summarize one or more complete 100-round Argiope CIFAR-10 runs."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


def read_run(path):
    root = Path(path)
    manifest = json.loads((root / 'manifest.json').read_text())
    job = manifest['job']
    directory = root / 'jobs' / job['id']
    completion = json.loads((directory / 'completion.json').read_text())
    metrics = (directory / 'round_metrics.jsonl').read_bytes()
    rows = [json.loads(line) for line in metrics.splitlines()]
    if completion['source_signature'] != manifest['source_signature'] or completion['config_digest'] != job['config_digest']:
        raise ValueError(f'{root}: signature or config mismatch')
    if completion['checkpoint_policy'] != 'disabled' or completion['metrics_sha256'] != hashlib.sha256(metrics).hexdigest():
        raise ValueError(f'{root}: completion or metric checksum mismatch')
    if job['rounds'] != 100 or completion['completed_rounds'] != 100 or [r['round_id'] for r in rows] != list(range(1, 101)):
        raise ValueError(f'{root}: not a complete 100-round run')
    final = rows[-10:]
    accuracy = statistics.mean(r['clean_accuracy'] for r in final)
    target_rate = statistics.mean(r['backdoor_accuracy'] for r in final)
    backdoored = any(r['backdoor_accuracy'] > 50 for r in rows[30:])
    return dict(run_id=job['id'], N=job['N'], tree=f"{int(job['N'] ** .5)}x{int(job['N'] ** .5)}" if job['topology'] else 'flat',
                method=job['aggregation'], multi_krum_m=job.get('multi_krum_m'), attack_enabled=job['attack_enabled'],
                training_seed=job['training_seed'], tree_seed=job['tree_master_seed'] if job['topology'] else '',
                clean_accuracy_last10_pct=round(accuracy, 6), asr_all_images_last10_pct=round(target_rate, 6),
                backdoor_any_round_31_to_100=backdoored, metrics_sha256=completion['metrics_sha256'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('outputs', nargs='+', type=Path, help='Run output directories')
    p.add_argument('--csv', type=Path, help='Write run-level CSV to this path')
    args=p.parse_args()
    rows=[read_run(path) for path in args.outputs]
    if len({r['run_id'] for r in rows}) != len(rows):
        raise ValueError('duplicate run IDs')
    stream=args.csv.open('w', newline='') if args.csv else None
    try:
        import sys
        w=csv.DictWriter(stream or sys.stdout, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    finally:
        if stream:stream.close()


if __name__=='__main__':main()
