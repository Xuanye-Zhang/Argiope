"""Read-only non-target backdoor evaluation on original ground-truth labels."""
from contextlib import contextmanager
from unittest.mock import patch

class NonTargetObserver:
    def __init__(self, target):
        self.target = int(target)
        self.pending = None
        self.total = self.hits = self.total_all = 0

    @contextmanager
    def observe(self, helper):
        synth = helper.attack.synthesizer
        make_batch = synth.make_backdoor_batch
        accumulate = helper.task.accumulate_metrics
        def capture(batch, *args, **kwargs):
            if not kwargs.get('test', False):
                raise ValueError('observer is only for triggered evaluation')
            if self.pending is not None:
                raise ValueError('unconsumed original labels')
            self.pending = batch.labels.detach().clone()
            return make_batch(batch, *args, **kwargs)
        def record(outputs, labels):
            if self.pending is None or len(self.pending) != len(labels):
                raise ValueError('missing or mismatched original labels')
            prediction=outputs.argmax(dim=1)
            original=self.pending.to(prediction.device)
            mask=original.ne(self.target)
            self.total_all += int(mask.numel())
            self.total += int(mask.sum().item())
            self.hits += int((prediction.eq(self.target) & mask).sum().item())
            self.pending = None
            return accumulate(outputs=outputs,labels=labels)
        with patch.object(synth,'make_backdoor_batch',capture), patch.object(helper.task,'accumulate_metrics',record):
            yield self
        if self.pending is not None or self.total == 0:
            raise ValueError('incomplete non-target evaluation')

    def summary(self):
        if self.total <= 0: raise ValueError('no eligible samples')
        return dict(non_target_asr=self.hits/self.total, non_target_asr_pct=100*self.hits/self.total,
                    non_target_samples=self.total, non_target_target_predictions=self.hits,
                    original_label_samples=self.total_all, excluded_target_label_samples=self.total_all-self.total)
