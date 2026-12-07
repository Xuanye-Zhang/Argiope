from types import SimpleNamespace
import pytest
import torch
from utils.argiope_nontarget_observer import NonTargetObserver

class Synth:
    def make_backdoor_batch(self,batch,test=False,attack=True):
        return SimpleNamespace(labels=torch.full_like(batch.labels,8))
class Task:
    def __init__(self): self.seen=[]
    def accumulate_metrics(self,outputs,labels): self.seen.append(labels.clone())

def test_non_target_counts_original_labels_and_preserves_existing_metric():
    h=SimpleNamespace(attack=SimpleNamespace(synthesizer=Synth()),task=Task())
    batch=SimpleNamespace(labels=torch.tensor([1,8,2,3]))
    scores=torch.full((4,10),-1.0); scores[0,8]=2;scores[1,8]=2;scores[2,2]=2;scores[3,8]=2
    observer=NonTargetObserver(8)
    with observer.observe(h):
        poisoned=h.attack.synthesizer.make_backdoor_batch(batch,test=True,attack=True)
        h.task.accumulate_metrics(outputs=scores,labels=poisoned.labels)
    s=observer.summary()
    assert s['non_target_samples']==3 and s['non_target_target_predictions']==2
    assert s['non_target_asr']==pytest.approx(2/3) and s['excluded_target_label_samples']==1
    assert h.task.seen[0].tolist()==[8,8,8,8] and batch.labels.tolist()==[1,8,2,3]

def test_missing_batch_and_unconsumed_batch_are_rejected():
    h=SimpleNamespace(attack=SimpleNamespace(synthesizer=Synth()),task=Task())
    with pytest.raises(ValueError,match='missing'):
        with NonTargetObserver(8).observe(h):h.task.accumulate_metrics(outputs=torch.zeros(1,10),labels=torch.tensor([8]))
    with pytest.raises(ValueError,match='incomplete'):
        with NonTargetObserver(8).observe(h):h.attack.synthesizer.make_backdoor_batch(SimpleNamespace(labels=torch.tensor([1])),test=True)
