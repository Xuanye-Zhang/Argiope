"""Idealized O(K)-per-validator full recomputation baseline."""

import time
from typing import Optional, Sequence

from aggregation.base import AggregationFunction
from attacks.aggregator.base import AggregatorAdversary
from core.round_context import RoundContext
from protocol.base import AggregationProtocol, ProtocolResult


class FullVerifyProtocol(AggregationProtocol):
    def __init__(self, num_validators: int,
                 adversary: Optional[AggregatorAdversary] = None,
                 execute_all_validators: bool = False) -> None:
        if num_validators < 1:
            raise ValueError("num_validators must be positive")
        self.num_validators = num_validators
        self.adversary = adversary or AggregatorAdversary()
        self.execute_all_validators = execute_all_validators

    def execute(self, updates: Sequence, aggregation_fn: AggregationFunction,
                context: RoundContext) -> ProtocolResult:
        proposal_started = time.perf_counter()
        expected = aggregation_fn.aggregate(updates)
        proposal = self.adversary.manipulate(updates, aggregation_fn, expected, context)
        proposal_time = time.perf_counter() - proposal_started

        verification_started = time.perf_counter()
        expected_digest = expected.digest()
        proposal_digest = proposal.update.digest()
        matches = proposal_digest == expected_digest
        verification_invocations = 1
        if self.execute_all_validators:
            for _ in range(self.num_validators - 1):
                validator_result = aggregation_fn.aggregate(updates)
                if validator_result.digest() != expected_digest:
                    matches = False
                verification_invocations += 1
        verification_time = time.perf_counter() - verification_started

        accepted = proposal.update if matches else expected
        num_updates = len(updates)
        num_elements = sum(update.num_tensor_elements for update in updates)
        return ProtocolResult(update=accepted, metadata={
            "protocol_name": "full_verify",
            "aggregation_name": type(aggregation_fn).__name__,
            "aggregator_attack": proposal.metadata.get("attack", "none"),
            "attack_active": proposal.actual_execution != type(aggregation_fn).__name__,
            "proposal_digest": proposal_digest,
            "expected_digest": expected_digest,
            "accepted_digest": accepted.digest(),
            "proposal_matches_expected": matches,
            "attack_detected": not matches,
            "accepted": True,
            "fallback_used": not matches,
            "num_submitted_updates": num_updates,
            "num_validators": self.num_validators,
            "per_validator_processed_updates": num_updates,
            "total_verification_processed_updates": self.num_validators * num_updates,
            "per_validator_processed_elements": num_elements,
            "total_verification_processed_elements": self.num_validators * num_elements,
            "aggregation_invocations_logical": self.num_validators,
            "aggregation_invocations_physical": verification_invocations,
            "execute_all_validators": self.execute_all_validators,
            "proposal_aggregation_wall_time": proposal_time,
            "verification_wall_time": verification_time,
        })
