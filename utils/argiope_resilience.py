"""Population with per-round client orders, and read-only Krum diagnostics."""
from contextlib import contextmanager
import random
import time
from unittest.mock import patch

from utils import argiope_paper_matrix as shared

ROOT = shared.ROOT


def population(n, rounds=100):
    """Fixed partition and malicious IDs (seed 1) plus one client order per round."""
    result = shared.population(n)
    rng = random.Random(1)
    shuffled = list(range(50000))
    rng.shuffle(shuffled)
    shared.require(rng.sample(range(n), (n-1)//3) == result['malicious_client_ids'],
                   'population RNG replay differs')
    result['client_orders'] = [rng.sample(range(n), n) for _ in range(rounds)]
    return result


class ResilienceDiagnostics:
    """Observe production-selected Krum deltas without a second distance pass."""
    def __init__(self, job, round_id, helper, pop):
        from argiope.seeds import effective_tree_seed
        from argiope.tree import build_tree
        self.job, self.round_id = job, round_id
        self.malicious = set(pop['malicious_client_ids'])
        self.parameter_names = dict(helper.task.model.named_parameters())
        self.records = []
        self.tree = (build_tree([f'leaf:{i}' for i in range(job['N'])], job['topology'],
                     seed=effective_tree_seed(job['tree_master_seed'], round_id, 'per_round')) if job['topology'] else None)
        self.nodes = [node for level in self.tree.levels for node in level] if self.tree else []

    @contextmanager
    def observe(self):
        if self.job['aggregation'] != 'krum':
            yield self
            return
        import torch
        from aggregation.krum import Krum
        from utils.krum_diagnostics import norm_breakdown
        original = Krum.aggregate
        observer = self

        def aggregate(reducer, updates):
            if any(v.is_cuda for u in updates for v in u.state_dict.values()):
                torch.cuda.synchronize()
            started = time.perf_counter()
            out = original(reducer, updates)
            # Score extraction in the production reducer already synchronizes CUDA distances.
            elapsed = time.perf_counter()-started
            selected = updates[out.metadata['selected_index']]
            node = observer.nodes[len(observer.records)] if observer.nodes else None
            observer.records.append(dict(round_id=observer.round_id, node_id=node.node_id if node else 'flat',
                selected_client_id=selected.participant_id, selected_is_malicious=selected.participant_id in observer.malicious,
                selected_child_id=node.child_ids[out.metadata['selected_index']] if node else f'leaf:{selected.participant_id}',
                selected_score=out.metadata['krum_scores'][out.metadata['selected_index']],
                selected_update_norm=norm_breakdown(selected.state_dict, observer.parameter_names),
                output_norm=norm_breakdown(out.state_dict, observer.parameter_names), production_aggregation_seconds=elapsed))
            return out
        with patch.object(Krum, 'aggregate', aggregate):
            yield self

    def enrich(self, result, nodes, position):
        records = {r['node_id']: r for r in self.records}
        descendants = {f'leaf:{i}': [i] for i in range(self.job['N'])}
        compromised = {k: ids[0] in self.malicious for k, ids in descendants.items()}
        groups = []
        if self.tree:
            for level, f in zip(self.tree.levels, self.job['local_f']):
                for node in level:
                    ids = [i for child in node.child_ids for i in descendants[child]]
                    bad_children = sum(compromised[k] for k in node.child_ids)
                    descendants[node.node_id] = ids
                    compromised[node.node_id] = bad_children > f
                    groups.append(dict(node_id=node.node_id, child_ids=list(node.child_ids), participant_ids=ids,
                        malicious_participant_ids=[i for i in ids if i in self.malicious],
                        malicious_descendant_count=sum(i in self.malicious for i in ids), f=f,
                        symbolically_bad_child_count=bad_children, symbolic_threshold_violation=bad_children > f))
            position.update(groups=groups, topology=self.tree.to_dict(),
                            symbolic_root_threshold_violation=compromised[self.tree.levels[-1][0].node_id])
        group_map = {r['node_id']: r for r in groups}
        enriched = [{**n, **group_map.get(n['node_id'], {}), **records.get(n['node_id'], {})} for n in nodes]
        if self.records:
            result.metadata['krum_selection'] = self.records[-1]
            result.metadata['production_aggregation_wall_time_seconds'] = sum(r['production_aggregation_seconds'] for r in self.records)
        result.metadata['symbolic_threshold_violations'] = sum(r['symbolic_threshold_violation'] for r in groups)
        result.metadata['diagnostic_timing_note'] = 'Protocol timers include read-only diagnostics; production Krum time is separate. Symbolic thresholds are not ASR.'
        return enriched, position


