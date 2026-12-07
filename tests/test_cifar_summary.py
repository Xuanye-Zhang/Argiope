import hashlib
import json

import pytest
from scripts.summarize_cifar10 import read_run


def test_summary_uses_last_ten_rounds_and_late_failure(tmp_path):
    job=dict(id='run',N=81,topology=[9,9],aggregation='multi_krum',multi_krum_m=4,
             attack_enabled=True,training_seed=1,tree_master_seed=1234,config_digest='config',rounds=100)
    (tmp_path/'manifest.json').write_text(json.dumps(dict(job=job,source_signature='source')))
    directory=tmp_path/'jobs'/'run';directory.mkdir(parents=True)
    rows=[dict(round_id=i,clean_accuracy=float(i),backdoor_accuracy=60.0 if i==31 else 10.0) for i in range(1,101)]
    raw=''.join(json.dumps(x)+'\n' for x in rows).encode();(directory/'round_metrics.jsonl').write_bytes(raw)
    (directory/'completion.json').write_text(json.dumps(dict(source_signature='source',config_digest='config',
        checkpoint_policy='disabled',metrics_sha256=hashlib.sha256(raw).hexdigest(),completed_rounds=100)))
    result=read_run(tmp_path)
    assert result['clean_accuracy_last10_pct']==95.5
    assert result['asr_all_images_last10_pct']==10
    assert result['backdoor_any_round_31_to_100'] is True
    rows.pop();(directory/'round_metrics.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    with pytest.raises(ValueError):read_run(tmp_path)
