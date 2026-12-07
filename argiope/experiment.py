"""Build one treatment and the effective FL configuration recorded with it."""

from pathlib import Path
from typing import Any

from argiope.config import DEFAULT_CONFIG, load_runner_config
from utils import argiope_paper_matrix as shared


METHOD_NAMES = {
    "nnm-tm": "nnm",
    "multi-krum": "multi_krum",
    "krum": "krum",
    "fedavg": "fedavg",
}


def build_job(args: Any, output: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve one treatment using the historical FL defaults.

    Paper notation: ``m`` is fanout, ``k`` is the Multi-Krum selection count.
    The stored ``multi_krum_m`` field remains for runtime compatibility.
    """
    n = args.size**2
    f = (n - 1) // 3
    tree = args.structure == "tree"
    shape = [args.size, args.size] if tree else []
    aggregation = METHOD_NAMES[args.method]
    if aggregation == "fedavg" and tree:
        raise ValueError("FedAvg baseline is flat only")

    rounds = 1 if args.smoke else getattr(args, "rounds", 100)
    if args.size < 3 or rounds < 1:
        raise ValueError("size must be >= 3 and rounds must be >= 1")

    config = load_runner_config(getattr(args, "config", DEFAULT_CONFIG))["training"]
    config.update(
        data_path=str(args.data_dir.resolve()),
        batch_size=getattr(args, "batch_size", 64),
        lr=getattr(args, "lr", 0.1),
        momentum=getattr(args, "momentum", 0.9),
        decay=getattr(args, "weight_decay", 0.0005),
        epochs=rounds,
        max_batch_id=0 if args.smoke else None,
        num_clients_total=n,
        clients_per_round=n,
        fl_local_epochs=getattr(args, "local_epochs", 2),
        fl_number_of_adversaries=f,
        aggregation_num_byzantine=f,
        aggregation=aggregation,
        protocol="argiope_tree" if tree else "centralized",
        device=args.device,
        distance_device=args.distance_device,
        backdoor_label=getattr(args, "target_label", 8),
        poisoning_proportion=getattr(args, "poisoning_proportion", 1.0),
    )
    if aggregation == "nnm":
        config["nnm_base_aggregation"] = "trimmed_mean"
    if tree:
        config.update(
            argiope_fanouts=shape,
            argiope_tree_seed=args.tree_seed,
            argiope_tree_refresh="per_round",
            argiope_randomize=True,
            argiope_local_f_policy="threshold",
            argiope_local_byzantine=None,
        )

    local_f = shared.local_fs(shape, "nnm" if aggregation == "nnm" else "krum") if tree else [f]
    requested_k = getattr(args, "k", getattr(args, "m", None))
    k = None
    if aggregation == "multi_krum":
        k = (
            min(width - bound - 2 for width, bound in zip(shape if tree else [n], local_f))
            if requested_k is None else requested_k
        )
        if not all(1 <= k <= width - bound - 2
                   for width, bound in zip(shape if tree else [n], local_f)):
            raise ValueError("k is invalid for at least one aggregation level")
        config["aggregation_multi_krum_m"] = k  # Historical Params field.
    elif requested_k is not None:
        raise ValueError("--k applies only to Multi-Krum")

    mode = "attack" if args.attack else "clean"
    ident = (
        f"n{n}_{args.structure}_{aggregation}_{mode}_"
        f"train{args.training_seed}_tree{args.tree_seed}_{rounds}r"
    )
    config["name"] = "argiope-" + ident
    config_path = (output / "generated_config.yaml").resolve()
    common = {
        key: value for key, value in config.items()
        if key not in {"aggregation", "aggregation_multi_krum_m", "nnm_base_aggregation", "protocol", "name"}
        and not key.startswith("argiope_")
    }
    work = shared.distance_work(n, shape)
    if aggregation == "fedavg":
        work.update(pairs=0, peak_pairs=0, critical_pairs=0, pairs_by_level=[0])

    job = dict(
        id=ident,
        experiment_name=config["name"],
        N=n,
        f=f,
        topology=shape,
        aggregation=aggregation,
        protocol=config["protocol"],
        rounds=rounds,
        training_seed=args.training_seed,
        tree_master_seed=args.tree_seed,
        local_f=local_f,
        config=str(config_path),
        config_digest=shared.digest(config),
        common_config_digest=shared.digest(common),
        expected_work=work,
        multi_krum_m=k,
        attack_enabled=args.attack,
    )
    return job, config
