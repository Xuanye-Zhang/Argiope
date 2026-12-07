"""Logical work; intentionally not an analytical draft-table cost formula."""

COUNTERS = ("pairwise_distance_evaluations", "distance_tensor_elements_processed",
            "number_of_aggregation_invocations", "number_of_preprocessing_invocations",
            "distance_invocations")
LISTS = ("number_of_inputs_per_invocation", "distance_inputs_per_invocation")


def sum_work(items):
    items = list(items)
    result = {key: sum(item.get(key, 0) for item in items) for key in COUNTERS}
    result.update({key: [n for item in items for n in item.get(key, [])] for key in LISTS})
    return result


def aggregation_work(update, n):
    if "logical_work" in update.metadata:
        return dict(update.metadata["logical_work"])
    return sum_work([{"number_of_aggregation_invocations": 1,
                      "number_of_inputs_per_invocation": [n]}])
