import time
from typing import Sequence

from aggregation.base import AggregationFunction
from core.model_update import ModelUpdate
from core.round_context import RoundContext
from protocol.base import AggregationProtocol, ProtocolResult
from aggregation.work import aggregation_work


class CentralizedProtocol(AggregationProtocol):
    """Honest, single-process aggregation protocol used by legacy FL runs."""

    def execute(self, updates: Sequence[ModelUpdate],
                aggregation_fn: AggregationFunction,
                context: RoundContext) -> ProtocolResult:
        import torch
        for device in {v.device for u in updates for v in u.state_dict.values() if v.is_cuda}:
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        update = aggregation_fn.aggregate(updates)
        # Synchronize accelerator work before reporting elapsed aggregation time.
        for device in {v.device for v in update.state_dict.values() if v.is_cuda}:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        return ProtocolResult(update=update, metadata={
            "protocol_name": "centralized",
            "aggregation_name": type(aggregation_fn).__name__,
            "round_id": context.round_id,
            "num_submitted_updates": len(updates),
            "num_updates_processed": len(updates),
            "tensor_elements_processed": sum(x.num_tensor_elements for x in updates),
            "aggregation_wall_time": elapsed,
            "aggregation_wall_time_seconds": elapsed,
            "logical_work": aggregation_work(update, len(updates)),
            "malicious_leaf_count": sum(bool(u.metadata.get('malicious_leaf')) for u in updates),
            "accepted": True,
        })
