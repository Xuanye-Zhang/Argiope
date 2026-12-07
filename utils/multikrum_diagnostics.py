"""Read-only Multi-Krum selection and contributor tracing."""
from contextlib import contextmanager
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
from aggregation.krum import MultiKrum
from argiope.seeds import effective_tree_seed
from argiope.tree import build_tree
from utils.krum_diagnostics import norm_breakdown

class MultiKrumDiagnostics:
    def __init__(self, job, round_id, helper, pop):
        self.job, self.round_id = job, round_id
        self.malicious = set(pop['malicious_client_ids'])
        self.parameter_names = dict(helper.task.model.named_parameters())
        self.tree = (build_tree([f'leaf:{i}' for i in range(job['N'])], job['topology'],
                    seed=effective_tree_seed(job['tree_master_seed'], round_id, 'per_round')) if job['topology'] else None)
        self.nodes = [node for level in self.tree.levels for node in level] if self.tree else []
        self.contributors = {f'leaf:{i}': {i: 1.0} for i in range(job['N'])}
        self.descendants = {f'leaf:{i}': {i} for i in range(job['N'])}
        self.records, self.last_scores = [], None

    @torch.no_grad()
    def _record(self, aggregation, updates, output, elapsed):
        scores, neighbors = self.last_scores
        values = scores.detach().cpu().tolist()
        chosen = output.metadata['selected_indices']
        m = self.job['multi_krum_m']
        if chosen != sorted(range(len(values)), key=lambda i: (values[i], i))[:m]:
            raise ValueError('Multi-Krum did not choose the m lowest scores')
        if len(chosen) != m or neighbors != len(updates)-aggregation.num_byzantine-2:
            raise ValueError('Multi-Krum selected-count or neighbor-count mismatch')
        node = self.nodes[len(self.records)] if self.nodes else None
        child_ids = list(node.child_ids) if node else [f'leaf:{u.participant_id}' for u in updates]
        provenance = [self.contributors[key] for key in child_ids]
        selected_sources = [provenance[i] for i in chosen]
        combined = {}
        for source in selected_sources:
            for client, weight in source.items(): combined[client] = combined.get(client, 0.0) + weight/m
        descendants = set().union(*(self.descendants[key] for key in child_ids))
        selected_flags = [bool(set(source) & self.malicious) for source in selected_sources]
        norms = [norm_breakdown(updates[i].state_dict, self.parameter_names) for i in chosen]
        out_norm = norm_breakdown(output.state_dict, self.parameter_names)
        honest_scores=[s for s,p in zip(values,provenance) if not (set(p)&self.malicious)]
        malicious_scores=[s for s,p in zip(values,provenance) if set(p)&self.malicious]
        rec = dict(round_id=self.round_id,node_id=node.node_id if node else 'flat',level=node.level if node else 0,
            n=len(updates),f=aggregation.num_byzantine,m=m,nearest_count=neighbors,child_ids=child_ids,
            malicious_leaf_descendant_count=len(descendants & self.malicious),
            child_malicious_contributor_counts=[len(set(p)&self.malicious) for p in provenance],
            malicious_flag_semantics='contains_any_selected_malicious_leaf',
            malicious_child_count=sum(bool(set(p)&self.malicious) for p in provenance),
            selected_indices=chosen,selected_child_ids=[child_ids[i] for i in chosen],
            selected_client_ids=[updates[i].participant_id for i in chosen],
            selected_malicious_flags=selected_flags,malicious_selected_count=sum(selected_flags),
            malicious_fraction_selected=sum(selected_flags)/m,selected_scores=[values[i] for i in chosen],all_scores=values,
            selected_update_norms=norms,output_norm=out_norm,
            honest_score_median=median(honest_scores) if honest_scores else None,
            malicious_score_median=median(malicious_scores) if malicious_scores else None,
            selected_input_contributors=[{str(i):w for i,w in p.items()} for p in selected_sources],
            selected_input_malicious_contributor_counts=[len(set(p)&self.malicious) for p in selected_sources],
            selected_input_malicious_descendant_counts=[len(self.descendants[child_ids[i]]&self.malicious) for i in chosen],
            output_contributor_weights={str(i):w for i,w in combined.items()},
            output_malicious_contributor_count=len(set(combined)&self.malicious),
            output_malicious_weight=sum(w for i,w in combined.items() if i in self.malicious),
            production_aggregation_wall_time_seconds=elapsed)
        self.records.append(rec)
        if node:
            self.contributors[node.node_id]=combined
            self.descendants[node.node_id]=descendants

    @contextmanager
    def observe(self):
        original_aggregate, original_scores = MultiKrum.aggregate, MultiKrum._scores
        observer=self
        def scores(cls, updates, f):
            result=original_scores(updates,f); observer.last_scores=result; return result
        def aggregate(aggregation, updates):
            for device in {v.device for u in updates for v in u.state_dict.values() if v.is_cuda}: torch.cuda.synchronize(device)
            start=perf_counter(); output=original_aggregate(aggregation,updates)
            if any(v.is_cuda for v in output.state_dict.values()): torch.cuda.synchronize()
            observer._record(aggregation,updates,output,perf_counter()-start)
            return output
        with patch.object(MultiKrum,'_scores',classmethod(scores)), patch.object(MultiKrum,'aggregate',aggregate):
            yield self

    def enrich(self,result,node_rows,position):
        by_id={r['node_id']:r for r in self.records}
        if self.tree:
            descendants={f'leaf:{i}':[i] for i in range(self.job['N'])}
            compromised={f'leaf:{i}':i in self.malicious for i in range(self.job['N'])}
            groups=[]
            for level,f in zip(self.tree.levels,self.job['local_f']):
                for node in level:
                    ids=[i for child in node.child_ids for i in descendants[child]]
                    bad=sum(compromised[child] for child in node.child_ids)
                    descendants[node.node_id]=ids; compromised[node.node_id]=bad>f
                    groups.append(dict(node_id=node.node_id,child_ids=list(node.child_ids),participant_ids=ids,
                        malicious_participant_ids=[i for i in ids if i in self.malicious],
                        malicious_descendant_count=sum(i in self.malicious for i in ids),f=f,
                        symbolically_bad_child_count=bad,symbolic_threshold_violation=bad>f))
            position.update(groups=groups,topology=self.tree.to_dict(),
                symbolic_root_threshold_violation=compromised[self.tree.levels[-1][0].node_id])
        enriched=[{**row,**by_id.get(row['node_id'],{})} for row in node_rows]
        result.metadata['multikrum_selections']=self.records
        result.metadata['multikrum_selection']=self.records[-1]
        result.metadata['production_aggregation_wall_time_seconds']=sum(r['production_aggregation_wall_time_seconds'] for r in self.records)
        return enriched,position
