#!/usr/bin/env python3
"""Run one CIFAR-10 treatment with seeded parallel client training."""

import argparse
import hashlib
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from argiope.config import DEFAULT_CONFIG, load_runner_config
from argiope.experiment import build_job
from argiope.seeding import seed_all
from utils import argiope_runtime as runtime
from utils import argiope_paper_matrix as shared
from utils import argiope_resilience as population

logger = logging.getLogger(__name__)


def source_signature() -> str:
    """Hash executable Python, requirements, and the included YAML defaults."""
    files = sorted(
        path for path in ROOT.rglob("*.py")
        if not any(part in path.parts for part in (".venv", "__pycache__", "tests"))
    )
    names = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }
    for name in ("requirements.txt", "configs/cifar10.yaml"):
        names[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    return shared.digest(names)


def make_parser(argv: list[str] | None = None) -> argparse.ArgumentParser:
    """Use the YAML run section as defaults; explicit CLI options take priority."""
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    known, _ = config_parser.parse_known_args(argv)
    settings = load_runner_config(known.config)["run"]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=known.config,
                        help="YAML run and training settings")
    parser.add_argument("--size", type=int, default=settings["size"],
                        help="Square tree fanout; N=size² for flat and tree runs")
    parser.add_argument("--structure", choices=("flat", "tree"), default=settings["structure"])
    parser.add_argument("--method", choices=("nnm-tm", "multi-krum", "krum", "fedavg"),
                        default=settings["method"])
    attack = parser.add_mutually_exclusive_group()
    attack.add_argument("--attack", dest="attack", action="store_true")
    attack.add_argument("--no-attack", dest="attack", action="store_false")
    parser.set_defaults(attack=settings["attack"])
    parser.add_argument("--training-seed", type=int, default=settings["training_seed"])
    parser.add_argument("--tree-seed", type=int, default=settings["tree_seed"])
    parser.add_argument("--k", "--m", dest="k", type=int, default=settings["k"],
                        help="Multi-Krum selection count k; --m is a legacy alias")
    parser.add_argument("--rounds", type=int, default=settings["rounds"])
    parser.add_argument("--local-epochs", type=int, default=settings["local_epochs"])
    parser.add_argument("--batch-size", type=int, default=settings["batch_size"])
    parser.add_argument("--lr", type=float, default=settings["lr"])
    parser.add_argument("--momentum", type=float, default=settings["momentum"])
    parser.add_argument("--weight-decay", type=float, default=settings["weight_decay"])
    parser.add_argument("--poisoning-proportion", type=float,
                        default=settings["poisoning_proportion"])
    parser.add_argument("--target-label", type=int, default=settings["target_label"])
    parser.add_argument("--device", choices=("cpu", "cuda"), default=settings["device"])
    parser.add_argument("--distance-device", choices=("cpu", "cuda"),
                        default=settings["distance_device"])
    parser.add_argument("--cpu-threads", type=int, default=settings["cpu_threads"])
    parser.add_argument("--workers", type=int, default=settings.get("workers", 15),
                        help="Client training processes (2 CPU threads each); results do not depend on it")
    parser.add_argument("--data-dir", type=Path, default=settings["data_dir"],
                        help="External directory for CIFAR-10 download")
    parser.add_argument("--output", type=Path, default=settings["output"],
                        help="New, empty output directory")
    parser.add_argument("--smoke", action="store_true", default=settings["smoke"],
                        help="One round, one batch per client per local epoch; not a formal result")
    parser.add_argument("--resource-check", choices=("strict", "warn"),
                        default=settings.get("resource_check"),
                        help="Abort (strict) or only warn (warn) when the memory estimate exceeds "
                             "what is free; default: strict, or warn with --smoke")
    parser.add_argument("--worker-host-headroom-gib", type=float,
                        default=settings.get("worker_host_headroom_gib", 48.0),
                        help="Host RAM reserved for the client worker processes in the resource check")
    parser.add_argument("--worker-gpu-headroom-gib", type=float,
                        default=settings.get("worker_gpu_headroom_gib", 40.0),
                        help="GPU memory reserved for the client worker processes in the resource check")
    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Path:
    required = ("size", "structure", "method", "attack", "data_dir", "output")
    if any(getattr(args, key) is None for key in required):
        parser.error("size, structure, method, attack, data-dir and output "
                     "are required in YAML or on the command line")
    if args.device == "cpu" and args.distance_device != "cpu":
        parser.error("CPU training requires CPU distances")
    if (args.rounds < 1 or args.local_epochs < 1 or args.batch_size < 1
            or args.lr <= 0 or not 0 <= args.momentum < 1
            or args.weight_decay < 0 or not 0 <= args.poisoning_proportion <= 1
            or not 0 <= args.target_label < 10 or args.cpu_threads < 1 or args.workers < 1
            or args.worker_host_headroom_gib < 0 or args.worker_gpu_headroom_gib < 0):
        parser.error("invalid training or attack parameter")
    if args.resource_check is None:
        args.resource_check = "warn" if args.smoke else "strict"

    output = args.output.resolve()
    if output.exists():
        parser.error("output already exists; choose a new directory to preserve earlier runs")
    if output == ROOT or ROOT in output.parents:
        parser.error("choose an output directory outside the source tree")
    data_dir = args.data_dir.resolve()
    if data_dir == ROOT or ROOT in data_dir.parents:
        parser.error("choose a data directory outside the source tree")
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            parser.error("--device cuda requested but torch.cuda.is_available() is False; install a "
                         "CUDA build of PyTorch or use --device cpu --distance-device cpu")
    return output


def prepare_cifar10(data_dir: Path) -> None:
    """Download/verify CIFAR-10 once, before the worker processes open it."""
    import torchvision

    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        for train in (True, False):
            torchvision.datasets.CIFAR10(root=str(data_dir), train=train, download=True)
    except Exception as error:  # Network errors, corrupt archives, permissions.
        raise SystemExit(
            f"Could not prepare CIFAR-10 in {data_dir}: {error}\n"
            "Download https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz manually, place it "
            "in that directory, and rerun; torchvision verifies and extracts it.") from error


def main(argv: list[str] | None = None) -> None:
    parser = make_parser(argv)
    args = parser.parse_args(argv)
    output = validate_args(args, parser)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prepare_cifar10(args.data_dir.resolve())
    job, config = build_job(args, output)
    signature = source_signature()
    manifest = dict(
        schema=1,
        job=job,
        source_signature=signature,
        model=shared.model_info(),
        checkpoint_policy="disabled",
        note="one-round, one-batch smoke check" if args.smoke else "user-configured CIFAR-10 experiment",
        seed_policy="fixed initial population; per-client and tree seeds vary with supplied values",
    )

    output.mkdir(parents=True)
    (output / "populations").mkdir()
    shared.atomic_bytes(
        output / "generated_config.yaml", yaml.safe_dump(config, sort_keys=False).encode()
    )
    shared.write_json(output / "manifest.json", manifest)
    prepared_population = population.population(job["N"], max(100, job["rounds"]))
    shared.write_json(output / "populations" / f"n{job['N']}.json", prepared_population)

    if job["aggregation"] == "multi_krum":
        from utils.multikrum_diagnostics import MultiKrumDiagnostics as diagnostics
    else:
        from utils.argiope_resilience import ResilienceDiagnostics as diagnostics

    policy = dict(
        training_device=args.device,
        aggregation_device=config["aggregation_device"],
        distance_device=args.distance_device,
        cpu_threads=args.cpu_threads,
        workers=args.workers,
        resource_check=args.resource_check,
        worker_host_headroom_gib=args.worker_host_headroom_gib,
        worker_gpu_headroom_gib=args.worker_gpu_headroom_gib,
    )
    recorded = yaml.safe_load((output / "generated_config.yaml").read_text())
    shared.require(shared.digest(recorded) == job["config_digest"],
                   "generated config integrity failed")
    shared.require(source_signature() == signature, "source changed before execution")

    seed_all(config["random_seed"], config["deterministic_training"])
    logger.info("Starting %s", job["id"])
    runtime.run_worker(job, manifest, output, policy, False, "attempt_0001",
                       population_record=prepared_population, diagnostics_factory=diagnostics)
    shared.require(source_signature() == signature, "source changed during execution")
    shared.require(runtime.successful(job, output, signature), "completion validation failed")
    logger.info("Verified completion: %s", output)


if __name__ == "__main__":
    main()
