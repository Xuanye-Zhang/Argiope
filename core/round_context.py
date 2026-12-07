"""Explicit round-level identities and participant counts."""

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class RoundContext:
    round_id: int
    selected_client_ids: List[int]
    num_clients_total: int
    clients_per_round: int
    num_validators: Optional[int] = None
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.clients_per_round != len(self.selected_client_ids):
            raise ValueError("clients_per_round must equal selected_client_ids length")
        if self.clients_per_round > self.num_clients_total:
            raise ValueError("clients_per_round cannot exceed num_clients_total")
