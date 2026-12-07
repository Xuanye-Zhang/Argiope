"""Unverified protocol: accepts an aggregator's proposal without checking it."""

import time
from typing import Optional, Sequence

from aggregation.base import AggregationFunction
from attacks.aggregator.base import AggregatorAdversary
from core.round_context import RoundContext
from protocol.base import AggregationProtocol, ProtocolResult


class ByzantineNoVerifyProtocol(AggregationProtocol):
    def __init__(self, adversary: Optional[AggregatorAdversary] = None) -> None:
        self.adversary = adversary or AggregatorAdversary()

    def execute(self, updates: Sequence, aggregation_fn: AggregationFunction,
                context: RoundContext) -> ProtocolResult:
        started = time.perf_counter()
        honest = aggregation_fn.aggregate(updates)
        proposal = self.adversary.manipulate(updates, aggregation_fn, honest, context)
        accepted = proposal.update
        return ProtocolResult(update=accepted, metadata={
            "protocol_name": "byzantine_no_verify",
            "aggregation_name": type(aggregation_fn).__name__,
            "aggregator_attack": proposal.metadata.get("attack", "none"),
            "attack_active": proposal.actual_execution != type(aggregation_fn).__name__,
            "proposal_digest": accepted.digest(),
            "accepted_digest": accepted.digest(),
            "accepted": True,
            "verification_count": 0,
            "num_submitted_updates": len(updates),
            "aggregation_wall_time": time.perf_counter() - started,
        })
