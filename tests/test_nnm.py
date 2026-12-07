import pytest
import torch

from aggregation.distance import pairwise_squared_l2
from aggregation.factory import build_aggregation
from aggregation.nnm import NearestNeighborMixing, NNMAggregation
from aggregation.median import CoordinateMedian
from aggregation.trimmed_mean import TrimmedMean
from core.model_update import ModelUpdate


def updates(values, device="cpu", dtype=torch.float64):
    return [ModelUpdate(i, 1, {"w": torch.tensor([[v]], device=device, dtype=dtype),
                               "b": torch.tensor(v, device=device, dtype=dtype)},
                        100 if i == 0 else 1) for i, v in enumerate(values)]


def test_published_definition_n_minus_f_neighbors_and_explicit_composition():
    source = updates([0., 1., 3., 100., 101.])
    transform = NearestNeighborMixing()
    mixed = transform.transform(source, 1)
    assert len(mixed) == 5
    assert mixed[0].metadata["neighbor_indices"] == [0, 1, 2, 3]
    for i, u in enumerate(mixed):
        indices = u.metadata["neighbor_indices"]
        assert i in indices and len(indices) == 4
        expected = sum([0., 1., 3., 100., 101.][j] for j in indices) / 4
        assert u.state_dict["w"].shape == (1, 1)
        assert u.state_dict["b"].shape == ()
        assert u.state_dict["b"].item() == expected
        assert not u.state_dict["w"].requires_grad
        assert u.state_dict["w"].dtype == torch.float64
    result = NNMAggregation(num_byzantine=1, base_aggregation=CoordinateMedian()).aggregate(source)
    expected = CoordinateMedian().aggregate(mixed)
    assert result.digest() == expected.digest()
    assert result.metadata["logical_work"]["pairwise_distance_evaluations"] == 10
    assert result.metadata["logical_work"]["distance_tensor_elements_processed"] == 20
    assert result.metadata["logical_work"]["number_of_aggregation_invocations"] == 1


def test_ties_prioritize_self_then_input_order():
    mixed = NearestNeighborMixing().transform(updates([1., 1., 1., 1., 1.]), 2)
    assert mixed[4].metadata["neighbor_indices"] == [4, 0, 1]
    assert mixed[1].metadata["neighbor_indices"] == [1, 0, 2]


@pytest.mark.parametrize("f", [-1, 3, 1.5, True])
def test_invalid_fault_bound(f):
    with pytest.raises(ValueError, match="f < n/2"):
        NearestNeighborMixing().transform(updates([1., 2., 3., 4., 5.]), f)


def test_empty_and_missing_reducer():
    with pytest.raises(ValueError):
        NearestNeighborMixing().transform([], 0)
    with pytest.raises(ValueError, match="required"):
        build_aggregation("nnm", num_byzantine=1)


def test_f_zero_is_full_mean_without_sample_weighting():
    mixed = NearestNeighborMixing().transform(updates([0., 1., 8.]), 0)
    assert all(u.state_dict["b"].item() == 3 for u in mixed)


def test_trimmed_mean_composition_matches_scalar_reference_and_scales_once():
    values = [-20., -1., 0., 2., 5., 11., 100.]
    n, f = len(values), 2
    mixed = []
    for i, value in enumerate(values):
        indices = sorted(range(n), key=lambda j: (-1 if j == i else (value-values[j])**2, j))[:n-f]
        mixed.append(sum(values[j] for j in indices)/(n-f))
    expected = sum(sorted(mixed)[f:n-f])/(n-2*f)
    aggregation = build_aggregation("nnm", num_byzantine=f, nnm_base_aggregation="trimmed_mean", server_lr=0.3)
    result = aggregation.aggregate(updates(values))
    assert aggregation.num_byzantine == aggregation.base_aggregation.num_byzantine == f
    assert aggregation.base_aggregation.server_lr == 1.0
    assert result.state_dict["b"].item() == pytest.approx(expected*0.3)
    assert result.metadata["base_metadata"]["num_byzantine"] == f


def test_trimmed_mean_rejects_bound_mismatch_at_construction_and_execution():
    with pytest.raises(ValueError, match="same node-local"):
        NNMAggregation(num_byzantine=2, base_aggregation=TrimmedMean(num_byzantine=1))
    aggregation = build_aggregation("nnm", num_byzantine=1, nnm_base_aggregation="trimmed_mean")
    aggregation.base_aggregation.num_byzantine = 2
    with pytest.raises(ValueError, match="same node-local"):
        aggregation.aggregate(updates([0., 1., 2., 3., 4.]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64, torch.complex64])
def test_dtype_preservation_and_detached_output(dtype):
    source = updates([0., 1., 2.], dtype=dtype)
    source[0].state_dict["w"].requires_grad_(True)
    result = NearestNeighborMixing().transform(source, 1)
    assert result[0].state_dict["w"].dtype == dtype
    assert not result[0].state_dict["w"].requires_grad
    assert result[0].digest()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_matches_cpu():
    cpu = NearestNeighborMixing().transform(updates([0., 1., 3., 100., 101.]), 1)
    gpu = NearestNeighborMixing().transform(updates([0., 1., 3., 100., 101.], "cuda"), 1)
    for c, g in zip(cpu, gpu):
        assert g.state_dict["w"].is_cuda
        assert torch.equal(c.state_dict["w"], g.state_dict["w"].cpu())


def test_complex_l2_is_squared_magnitude_and_counts_unordered_pairs():
    source = [ModelUpdate(i, 1, {"w": torch.tensor([v], dtype=torch.complex128)}, 1)
              for i, v in enumerate([1+2j, 4+6j])]
    distances, work = pairwise_squared_l2(source)
    assert distances[0, 1].item() == 25
    assert distances[0, 0].item() == 0
    assert work["pairwise_distance_evaluations"] == 1


def test_bad_shapes_and_nonfinite_inputs_fail():
    source = updates([0., 1., 3.])
    source[0].state_dict["w"] = torch.ones(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="incompatible"):
        NearestNeighborMixing().transform(source, 1)
    with pytest.raises(ValueError, match="finite"):
        NearestNeighborMixing().transform(updates([0., float("nan"), 1.]), 1)
