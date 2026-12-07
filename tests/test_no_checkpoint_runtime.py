import json

import pytest

from utils.argiope_runtime import file_digest, successful


def test_completion_validates_metrics_without_checkpoint(tmp_path):
    job = {'id': 'sample', 'rounds': 2, 'config_digest': 'config'}
    folder = tmp_path/'jobs'/'sample'
    folder.mkdir(parents=True)
    metrics = folder/'round_metrics.jsonl'
    metrics.write_text('{"round_id": 1}\n{"round_id": 2}\n')
    (folder/'completion.json').write_text(json.dumps(dict(job_id='sample', completed_rounds=2,
        source_signature='source', config_digest='config', checkpoint_policy='disabled',
        metrics_sha256=file_digest(metrics))))
    assert successful(job, tmp_path, 'source')
    assert not (folder/'checkpoints').exists()
    metrics.write_text('{"round_id": 1}\n{"round_id": 2, "altered": true}\n')
    with pytest.raises(ValueError, match='checksum'):
        successful(job, tmp_path, 'source')
