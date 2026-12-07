"""Small synthetic checks of the Figure 3 speed benchmark (no full-size updates)."""
import math

import pytest
import torch

from argiope.execution import ArgiopeTreeProtocol
from core.round_context import RoundContext
from scripts.benchmark_speed import build_cases, main
from utils import speed_benchmark as speed


@pytest.mark.parametrize('method', speed.METHODS)
def test_tree_matches_the_cifar_tree_protocol(method):
    """Depth-first benchmark execution equals ArgiopeTreeProtocol on the same inputs."""
    fanouts, d = [5, 5], 7
    c = speed.case(method, 25, fanouts)
    actual, timing = speed.execute(c, d, 'cpu', 1234)
    inputs = [speed.leaf(i, d, 1234) for i in range(25)]
    template = speed.make_reducer(method, 5, speed.node_threshold(method, 5))
    protocol = ArgiopeTreeProtocol(fanouts=fanouts, tree_seed=1234, tree_refresh='per_round')
    expected = protocol.execute(inputs, template, RoundContext(1, list(range(25)), 25, 25))
    assert torch.equal(actual.state_dict['weight'], expected.update.state_dict['weight'])
    assert timing['aggregation_seconds'] <= timing['total_seconds']


@pytest.mark.parametrize('method', speed.METHODS)
def test_flat_matches_direct_reducer(method):
    c = speed.case(method, 13)
    actual, _ = speed.execute(c, 5, 'cpu', 7)
    expected = speed.make_reducer(method, 13, 4).aggregate([speed.leaf(i, 5, 7) for i in range(13)])
    assert torch.equal(actual.state_dict['weight'], expected.state_dict['weight'])


def test_thresholds_and_multi_krum_k_follow_the_paper():
    tree = speed.case('multi-krum', 225, (15, 15))
    assert tree['local_f'] == [6, 6] and tree['multi_krum_k'] == [7, 7]
    flat = speed.case('multi-krum', 225)
    assert flat['local_f'] == [74] and flat['multi_krum_k'] == [149]
    assert speed.case('nnm-tm', 225, (15, 15))['local_f'] == [7, 7]
    assert speed.case('krum', 225, (15, 15))['work']['pairs'] == 16 * math.comb(15, 2)


def test_presets_cover_figure3_panels():
    assert speed.PRESETS['fig3a']['dimension'] == speed.RESNET18_DIMENSION
    assert set(speed.PRESETS['fig3a']['methods']) == {'krum', 'multi-krum', 'nnm-tm'}
    assert speed.PRESETS['fig3c']['trees'][-1] == (99, 99)
    cases = build_cases([(15, 15)], speed.METHODS, flat=True)
    assert len(cases) == 6


def test_measure_is_repeatable():
    result = speed.measure(speed.case('nnm-tm', 9, (3, 3)), 4, 'cpu', 1234, warmup=1, repetitions=2)
    assert result['timing']['aggregation_seconds']['samples'] == 2
    assert len(result['output_digest']) == 64


def test_cli_end_to_end(tmp_path):
    main(['--tree', '5x5', '--dimension', '16', '--device', 'cpu', '--threads', '1',
          '--repetitions', '1', '--output', str(tmp_path)])
    lines = (tmp_path / 'speedups.csv').read_text().splitlines()
    assert len(lines) == 1 + len(speed.METHODS)
    # A second call skips the measured cases.
    main(['--tree', '5x5', '--dimension', '16', '--device', 'cpu', '--threads', '1',
          '--repetitions', '1', '--output', str(tmp_path)])
    assert len((tmp_path / 'results.jsonl').read_text().splitlines()) == 2 * len(speed.METHODS)
