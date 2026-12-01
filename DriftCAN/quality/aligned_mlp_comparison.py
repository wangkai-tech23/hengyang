"""Supervised frame MLP baseline for the same Car-Hacking splits and threshold rule."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from ablation_backbone import evaluate_with_breakdown, low_rate_segments
from causal_quality import run_classifier, validation_threshold
from rerun_quality import score, set_seed, train_all
from timing_stress import reference_parts
from unified_quality import load_captures, prepare_global_splits


class FrameMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_dim=32)
        self.classifier = nn.Sequential(nn.Linear(9, 64), nn.ReLU(),
                                        nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))

    def causal_logits(self, ids, payload, delta_t, state):
        features = torch.cat((payload.reshape(len(payload), 8), torch.log1p(delta_t * 1000)), dim=1)
        return self.classifier(features)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cached = Path('results/extended_metrics')
    original = json.loads((cached/'summary.json').read_text())['rows']['Car-Hacking unified']
    sources = load_captures(cached/'capture_arrays.pt')
    splits, nodes, audit, names, _, _ = prepare_global_splits(sources, device)
    assert audit == original['split_audit']
    train, val, nominal = splits
    parts, remap, expected_nodes = reference_parts(original, sources)
    assert nodes == expected_nodes
    low = list(low_rate_segments(parts, remap, device))
    del parts, sources, splits
    print('MLP split sizes:',[sum(len(item.y) for item in seq) for seq in (train,val,nominal,low)],flush=True)
    set_seed(7)
    model = FrameMLP().to(device)
    batch = 1536
    train_all(model, train, val, nodes, batch, 3, args.output)
    labels, margins = run_classifier(model,val,nodes,batch)
    threshold = validation_threshold(labels,margins,.05)
    result = {'method':'per-message MLP trained on the aligned split','seed':7,'epochs':3,
              'batch_size':batch,'learning_rate':.001,'validation':score(labels,margins,threshold),
              'nominal':evaluate_with_breakdown(model,nominal,nodes,batch,threshold,names),
              'low_rate':evaluate_with_breakdown(model,low,nodes,batch,threshold,names)}
    assert result['nominal']['all']['frames']==3800112 and result['low_rate']['all']['frames']==3455598
    (args.output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print('MLP NOMINAL',result['nominal']['all'],flush=True)
    print('MLP LOW RATE',result['low_rate']['all'],flush=True)


if __name__=='__main__':
    main()
