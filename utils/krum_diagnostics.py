"""Read-only Krum observers. Never used to choose or alter an update."""

from collections import defaultdict
from contextlib import contextmanager
import math
from unittest.mock import patch

import torch



@torch.no_grad()
def norm_breakdown(tensors, parameter_names=()):
    sums=defaultdict(list)
    parameter_names=set(parameter_names)
    for name,value in tensors.items():
        if not value.is_floating_point():
            continue
        kind=("parameters" if name in parameter_names else
              "running_mean" if name.endswith("running_mean") else
              "running_var" if name.endswith("running_var") else "other")
        sums[kind].append(value.detach().double().square().sum())
    squared={k:torch.stack(v).sum().item() for k,v in sums.items()}
    return {"total":math.sqrt(sum(squared.values())),
            **{k:math.sqrt(squared.get(k,0.0)) for k in ("parameters","running_mean","running_var","other")}}


class PredictionObserver:
    def __init__(self,target,num_classes=10):
        self.target=target
        self.histogram=[0]*num_classes
        self.correct=self.total=0
        self.entropy_sum=0.0

    @torch.no_grad()
    def record(self,outputs,labels):
        predictions=outputs.argmax(dim=1)
        hist=torch.bincount(predictions,minlength=len(self.histogram)).cpu().tolist()
        self.histogram=[a+b for a,b in zip(self.histogram,hist)]
        self.total+=len(labels)
        self.correct+=(predictions==labels).sum().item()
        probabilities=outputs.double().softmax(dim=1)
        self.entropy_sum+=(-(probabilities*probabilities.clamp_min(1e-300).log()).sum(dim=1)).sum().item()

    def summary(self):
        probabilities=[v/self.total for v in self.histogram]
        return dict(histogram=self.histogram,target_class=self.target,
            target_prediction_fraction=self.histogram[self.target]/self.total,
            accuracy=100*self.correct/self.total,
            prediction_histogram_entropy_nats=-sum(p*math.log(p) for p in probabilities if p),
            mean_predictive_entropy_nats=self.entropy_sum/self.total,samples=self.total)

    @contextmanager
    def observe(self,task):
        original=task.accumulate_metrics
        def accumulate(outputs,labels):
            self.record(outputs,labels)
            return original(outputs,labels)
        with patch.object(task,"accumulate_metrics",accumulate):
            yield self
