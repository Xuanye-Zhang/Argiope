from argparse import Namespace
from pathlib import Path

import pytest
from scripts.run_cifar10 import build_job


def args(**overrides):
    values = dict(size=11, structure='flat', method='multi-krum', attack=True,
                  training_seed=1, tree_seed=1234, m=None, device='cuda',
                  distance_device='cuda', data_dir=Path('/tmp/cifar'), smoke=False)
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize('size,flat,tree', [(9,53,4),(11,79,5),(13,111,6),(15,149,7),(17,191,8)])
def test_maximum_multi_krum_bounds(size, flat, tree):
    for structure, expected in [('flat', flat), ('tree', tree)]:
        job, config = build_job(args(size=size, structure=structure), Path('/tmp/out'))
        assert job['multi_krum_m'] == config['aggregation_multi_krum_m'] == expected
        assert job['rounds'] == config['epochs'] == 100
        assert config['max_batch_id'] is None


def test_no_attack_retains_configured_fault_bounds():
    job, config = build_job(args(structure='tree',method='nnm-tm',attack=False), Path('/tmp/out'))
    assert job['attack_enabled'] is False and job['f'] == 40
    assert config['fl_number_of_adversaries'] == config['aggregation_num_byzantine'] == 40
    assert config['nnm_base_aggregation'] == 'trimmed_mean'
    assert config['argiope_tree_refresh'] == 'per_round'


def test_invalid_multi_krum_and_fedavg_tree_rejected():
    with pytest.raises(ValueError):
        build_job(args(structure='tree', m=6), Path('/tmp/out'))
    with pytest.raises(ValueError):
        build_job(args(structure='tree', method='fedavg'), Path('/tmp/out'))


def test_smoke_is_not_formal_run():
    job, config = build_job(args(smoke=True), Path('/tmp/out'))
    assert job['rounds'] == 1 and config['max_batch_id'] == 0
