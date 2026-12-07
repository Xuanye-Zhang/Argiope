from dataclasses import dataclass, field, asdict


@dataclass
class TreeAggregationRecord:
    round_id: int
    level: int
    node_id: str
    child_ids: list[str]
    child_digests: list[str]
    fanout: int
    aggregation_name: str
    local_num_byzantine: int
    output_digest: str
    logical_work: dict
    wall_time: float
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)
