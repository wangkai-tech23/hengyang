"""Retrain within the unchanged four-attack split and ablate one backbone part."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from causal_quality import TimedIDS, run_classifier, validation_threshold
from rerun_quality import build_segment, score, set_seed, train_all
from timing_stress import reference_parts
from unified_quality import load_captures, prepare_global_splits
from vehicular_ids.models.model import DualStreamIDSConfig

VARIANTS=('full','payload_only','time_only','no_neighbors')


class AblatedIDS(TimedIDS):
    def __init__(self, variant):
        super().__init__(DualStreamIDSConfig(hidden_dim=32))
        self.variant=variant

    def encode_node_features(self,payload_raw,delta_t):
        if self.variant in ('full','no_neighbors'):
            return super().encode_node_features(payload_raw,delta_t)
        payload=self._normalize_payload_input(payload_raw)
        dt=self._normalize_delta_t_input(torch.log1p(delta_t*1000))
        zero=payload.new_zeros((len(payload),self.config.hidden_dim))
        spatial=self.payload_encoder(payload) if self.variant=='payload_only' else zero
        temporal=torch.relu(self.time_encoder(dt)) if self.variant=='time_only' else zero
        fused=self.fusion_layer(torch.cat((spatial,temporal),dim=-1))
        return {'h_payload':spatial,'h_time':temporal,'h_node_fused':fused}

    def causal_logits(self,ids,payload,delta_t,state):
        if self.variant=='no_neighbors':
            fused=self.encode_node_features(payload,delta_t)['h_node_fused']
            return self.classify_embeddings(self.gnn.lin_r(fused))
        return super().causal_logits(ids,payload,delta_t,state)


def low_rate_segments(parts,remap,device):
    from types import SimpleNamespace
    rng=np.random.default_rng(2026)
    mapping=torch.from_numpy(remap.copy())
    for ids,ts,payload,labels in parts:
        kept=np.flatnonzero((labels==0)|(rng.random(len(labels))<.25))
        source=SimpleNamespace(
            node_idx=torch.from_numpy(ids[kept]),timestamps=torch.from_numpy(ts[kept]),
            payload_raw=payload[torch.from_numpy(kept)],labels=torch.from_numpy(labels[kept])
        )
        yield build_segment(source,slice(0,len(kept)),mapping,device)


def evaluate_with_breakdown(model,segments,nodes,batch,threshold,names):
    labels,margins=run_classifier(model,segments,nodes,batch)
    out={'all':score(labels,margins,threshold),'per_attack':{}}
    start=len(segments[0].y)
    for name,seg in zip(names,segments[1:]):
        end=start+len(seg.y)
        out['per_attack'][name]=score(labels[start:end],margins[start:end],threshold)
        start=end
    assert start==len(labels)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--epochs',type=int,default=3)
    args=p.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cached=Path('results/extended_metrics')
    original=json.loads((cached/'summary.json').read_text())['rows']['Car-Hacking unified']
    sources=load_captures(cached/'capture_arrays.pt')
    splits,nodes,audit,names,_,_=prepare_global_splits(sources,device)
    assert audit==original['split_audit']
    train,val,nominal=splits
    parts,remap,stress_nodes=reference_parts(original,sources)
    assert nodes==stress_nodes
    stress=list(low_rate_segments(parts,remap,device))
    del parts,sources,splits
    expected=json.loads(Path('results/low_rate_complete/summary.json').read_text())['cases']['Car-Hacking unified']['metrics']
    assert sum(len(s.y) for s in stress)==expected['frames']
    summary={}
    batch=1536
    for variant in VARIANTS:
        out=args.output/variant
        out.mkdir()
        set_seed(7)
        model=AblatedIDS(variant).to(device)
        print('BACKBONE START',variant,flush=True)
        if variant=='full':
            model.load_state_dict(torch.load(cached/'checkpoint.pt',map_location=device,weights_only=True))
        else:
            train_all(model,train,val,nodes,batch,args.epochs,out)
        y,m=run_classifier(model,val,nodes,batch)
        threshold=validation_threshold(y,m,.05)
        row={'checkpoint':str(cached/'checkpoint.pt' if variant=='full' else out/'checkpoint.pt'),
             'validation':score(y,m,threshold),
             'nominal':evaluate_with_breakdown(model,nominal,nodes,batch,threshold,names),
             'low_rate':evaluate_with_breakdown(model,stress,nodes,batch,threshold,names)}
        if variant=='full':
            assert all(row['low_rate']['all'][k]==expected[k] for k in ('tp','tn','fp','fn'))
        summary[variant]=row
        (out/'metrics.json').write_text(json.dumps(row,indent=2)+'\n')
        print('BACKBONE DONE',variant,row['nominal']['all'],row['low_rate']['all'],flush=True)
    (args.output/'summary.json').write_text(json.dumps({'seed':7,'epochs':args.epochs,'batch_size':batch,'variants':summary},indent=2)+'\n')


if __name__=='__main__':
    main()
