"""Normalize flat and tree work metrics into one record schema."""


def normalize_work_metrics(md):
    """Add flat/tree-independent work and timing keys to protocol metadata in place."""
    work = md.get("logical_work", {})
    if md.get("protocol_name") == "centralized" and work:
        md.setdefault("peak_node_work", dict(work))
        md.setdefault("critical_path_work", dict(work))
    peak = md.get("peak_node_work", work)
    critical = md.get("critical_path_work", work)
    md.update(
        protocol=md.get("protocol_name"),
        total_pairwise_distance_evaluations=work.get("pairwise_distance_evaluations"),
        total_distance_tensor_elements_processed=work.get("distance_tensor_elements_processed"),
        peak_node_pairwise_distance_evaluations=peak.get("pairwise_distance_evaluations"),
        critical_path_pairwise_distance_evaluations=critical.get("pairwise_distance_evaluations"),
        aggregation_wall_time=md.get("aggregation_wall_time_seconds", md.get("aggregation_wall_time")),
        local_f_by_level=md.get("local_f_per_level"),
        node_count_per_level=md.get("per_level_node_count"),
    )
    if md.get("protocol_name") == "centralized":
        md.setdefault("critical_path_wall_time", md["aggregation_wall_time"])
        md.setdefault("sequential_simulator_wall_time", md["aggregation_wall_time"])

