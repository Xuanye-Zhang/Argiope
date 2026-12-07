"""Load the public CIFAR-10 runner settings without changing legacy defaults."""

from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "cifar10.yaml"


def load_runner_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Return separate CLI defaults and the unchanged FL configuration template."""
    with Path(path).open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict) or set(document) != {"run", "training"}:
        raise ValueError("runner config must contain exactly 'run' and 'training' mappings")
    if not all(isinstance(document[key], dict) for key in ("run", "training")):
        raise ValueError("runner config sections must be mappings")
    return document
