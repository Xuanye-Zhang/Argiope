#!/usr/bin/env python3
"""Measure the speed-up of tree over flat aggregation (Figure 3) on synthetic updates.

Examples:
  python scripts/benchmark_speed.py --preset fig3a --device cuda --output speed-fig3a
  python scripts/benchmark_speed.py --tree 15x15 --methods krum multi-krum nnm-tm \\
      --dimension 4096 --device cpu --output speed-test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import speed_benchmark as speed  # noqa: E402
from utils.argiope_paper_matrix import available_resources  # noqa: E402


def parse_tree(text: str) -> tuple[int, ...]:
    try:
        fanouts = tuple(int(part) for part in text.lower().split('x'))
    except ValueError:
        raise argparse.ArgumentTypeError(f'invalid tree {text!r}; use bottom-up fan-outs like 15x15')
    if len(fanouts) < 2 or min(fanouts) < 3:
        raise argparse.ArgumentTypeError('a tree needs at least two levels and fan-outs >= 3')
    return fanouts


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--preset', choices=sorted(speed.PRESETS),
                        help='Trees, dimension and methods of one Figure 3 panel')
    parser.add_argument('--tree', action='append', type=parse_tree, default=[],
                        help='Bottom-up fan-outs, e.g. 15x15 or 15x15x15 (repeatable)')
    parser.add_argument('--methods', nargs='+', choices=speed.METHODS,
                        help='Aggregation rules (default: all, or those of the preset)')
    parser.add_argument('--dimension', type=int,
                        help=f'Update dimension D (default: preset value or {speed.RESNET18_DIMENSION:,}, '
                             'the CIFAR-10 ResNet-18)')
    parser.add_argument('--no-flat', action='store_true',
                        help='Only run the trees (no flat baseline, no speed-up)')
    parser.add_argument('--device', default='cuda', help='cpu, cuda or cuda:INDEX (default: cuda)')
    parser.add_argument('--threads', type=int, default=8, help='CPU threads for PyTorch')
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repetitions', type=int, default=5)
    parser.add_argument('--seed', type=int, default=1234, help='Seed of the inputs and tree assignment')
    parser.add_argument('--memory-limit-gib', type=float,
                        help='Skip cases whose estimate exceeds this (default: 80%% of free memory)')
    parser.add_argument('--check-only', action='store_true',
                        help='Print the cases and memory estimates without running anything')
    parser.add_argument('--output', type=Path, help='Directory for results.jsonl and speedups.csv')
    return parser


def build_cases(trees, methods, flat):
    cases, seen = [], set()
    for fanouts in trees:
        n = math.prod(fanouts)
        for method in methods:
            for shape in (((),) if flat else ()) + (fanouts,):
                c = speed.case(method, n, shape)
                if c['id'] not in seen:
                    seen.add(c['id'])
                    cases.append(c)
    return cases


def free_memory_gib(device) -> float | None:
    import torch
    if device.type == 'cuda':
        free, _ = torch.cuda.mem_get_info(device)
        return free / 2**30
    return available_resources()['host_available_gib']


def load_done(path: Path) -> dict:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row['key']] = row
    return done


def write_speedups(rows: list[dict], path: Path) -> list[dict]:
    flats = {(r['N'], r['method']): r for r in rows if not r['fanouts']}
    table = []
    for r in rows:
        flat = flats.get((r['N'], r['method']))
        if not r['fanouts'] or flat is None:
            continue
        f_med = flat['timing']['aggregation_seconds']['median']
        t_med = r['timing']['aggregation_seconds']['median']
        t_path = r['timing']['participant_path_seconds']['median']
        table.append(dict(
            N=r['N'], tree='x'.join(map(str, r['fanouts'])), method=r['method'], dimension=r['dimension'],
            device=r['environment']['device_name'], flat_seconds=f_med, tree_seconds=t_med,
            speedup=f_med / t_med, participant_speedup=f_med / t_path,
            flat_pairs=flat['work']['pairs'], tree_pairs=r['work']['pairs'],
            logical_reduction=flat['work']['pairs'] / r['work']['pairs']))
    if table:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return table


def main(argv=None) -> None:
    parser = make_parser()
    args = parser.parse_args(argv)
    preset = speed.PRESETS.get(args.preset, {})
    trees = args.tree or preset.get('trees', [])
    if not trees:
        parser.error('give --preset or at least one --tree')
    methods = args.methods or list(preset.get('methods', speed.METHODS))
    dimension = args.dimension or preset.get('dimension', speed.RESNET18_DIMENSION)
    if dimension < 1 or args.threads < 1 or args.warmup < 0 or args.repetitions < 1:
        parser.error('dimension, threads and repetitions must be positive; warmup >= 0')
    if not args.check_only and args.output is None:
        parser.error('--output is required unless --check-only is given')
    cases = build_cases(trees, methods, not args.no_flat)

    import torch
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            parser.error('CUDA requested but torch.cuda.is_available() is False; use --device cpu')
        device = torch.device('cuda', device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.set_device(device)
        device_name = torch.cuda.get_device_name(device)
    elif device.type == 'cpu':
        device_name = platform.processor() or platform.machine()
    else:
        parser.error('only cpu and cuda devices are supported')
    free = free_memory_gib(device)
    budget = args.memory_limit_gib or (0.8 * free if free is not None else None)
    print(f'D={dimension:,}  device={device} ({device_name})  threads={args.threads}  '
          f'memory budget={"unknown" if budget is None else f"{budget:.1f} GiB"}', flush=True)

    runnable = []
    for c in cases:
        need = speed.estimate_memory_gib(c, dimension)
        fits = budget is None or need <= budget
        print(f"  {c['id']:<36} pairs={c['work']['pairs']:>13,}  memory~{need:8.2f} GiB"
              f"{'' if fits else '  SKIP (over budget)'}", flush=True)
        if fits:
            runnable.append(c)
    if args.check_only:
        return

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    results_path = output / 'results.jsonl'
    done = load_done(results_path)
    environment = dict(device=str(device), device_name=device_name, threads=args.threads,
                       torch=str(torch.__version__), cuda=torch.version.cuda,
                       python=platform.python_version())
    for c in runnable:
        key = json.dumps(dict(id=c['id'], dimension=dimension, device=str(device), seed=args.seed,
                              warmup=args.warmup, repetitions=args.repetitions, threads=args.threads),
                         sort_keys=True)
        if key in done:
            print(f"  {c['id']}: already measured, skipped", flush=True)
            continue
        result = speed.measure(c, dimension, str(device), args.seed, args.warmup, args.repetitions)
        row = dict(key=key, **c, dimension=dimension, seed=args.seed, environment=environment, **result)
        with results_path.open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        done[key] = row
        print(f"  {c['id']}: median aggregation time "
              f"{result['timing']['aggregation_seconds']['median']:.4f} s", flush=True)

    current = [row for row in done.values() if row['dimension'] == dimension
               and row['environment']['device'] == str(device)]
    table = write_speedups(current, output / 'speedups.csv')
    if table:
        print('\nN      tree          method      flat [s]    tree [s]   speed-up  participant')
        for t in table:
            print(f"{t['N']:<6} {t['tree']:<13} {t['method']:<10} {t['flat_seconds']:>10.4f} "
                  f"{t['tree_seconds']:>10.4f} {t['speedup']:>9.1f}x {t['participant_speedup']:>9.1f}x")
        print(f'\nWrote {output / "speedups.csv"}')


if __name__ == '__main__':
    main()
