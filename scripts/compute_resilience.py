#!/usr/bin/env python3
"""Reproduce Table 2: exact probability that a round is compromised (Theorem 4.2).

Runs on CPU in a few seconds and needs no dataset or GPU. Fan-outs are bottom-up:
``--tree 9x25`` means groups of 9 participants under a root with 25 children.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from security.resilience import resilience_table  # noqa: E402

TABLE2_TREES = ("11x11", "7x17", "15x15", "9x25", "21x21", "9x49",
                "9x9x9", "27x27", "15x15x15", "45x75")


def parse_tree(text):
    try:
        fanouts = tuple(int(part) for part in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid tree {text!r}; use e.g. 15x15") from None
    if not fanouts or any(m < 3 for m in fanouts):
        raise argparse.ArgumentTypeError("every fan-out must be an integer >= 3")
    return fanouts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=parse_tree, action="append",
                        help="Bottom-up fan-outs such as 15x15 (repeatable); default: Table 2")
    parser.add_argument("--f", type=int, default=None,
                        help="Number of Byzantine participants; default floor((N-1)/3)")
    parser.add_argument("--csv", type=Path, help="Also write the table to this CSV file")
    args = parser.parse_args(argv)

    trees = args.tree or [parse_tree(t) for t in TABLE2_TREES]
    rows = resilience_table([(t, args.f) for t in trees])
    print(f"{'Tree':>9} {'N':>5} {'f':>5} {'Krum/Multi-Krum':>16} {'NNM':>12}")
    for r in rows:
        print(f"{r['tree']:>9} {r['N']:>5} {r['f']:>5} {r['krum']:>16.4g} {r['nnm']:>12.4g}")
    if args.csv:
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
