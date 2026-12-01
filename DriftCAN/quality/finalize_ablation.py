"""Run each gate ablation with the validation-selected multiplier."""
import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import torch

from ablation_backbone import low_rate_segments
from ablation_gate import CASES, benchmark, benchmark_windows, classify_case, encode
from rerun_quality import build_segment
from timing_stress import open_model, reference_parts
from unified_quality import load_captures


def nominal_segments(parts,remap,device):
    mapping=torch.from_numpy(remap)
    for ids,ts,payload,labels in parts:
        source=SimpleNamespace(
            node_idx=torch.from_numpy(ids),timestamps=torch.from_numpy(ts),
            payload_raw=payload,labels=torch.from_numpy(labels)
        )
        yield build_segment(source,slice(0,len(labels)),mapping,device)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cached=Path('results/extended_metrics')
    old=Path('results/midterm_ablation/gate')
    gates=json.loads((old/'summary.json').read_text())
    original=json.loads((cached/'summary.json').read_text())['rows']['Car-Hacking unified']
    selected=gates['config']['selected_lambda']
    thresholds=np.load(old/'thresholds.npz')
    cases=[replace(case,scale=selected) for case in CASES if case.name!='exact_incremental']
    tau={c.name:(thresholds['global_payload'],thresholds['global_time']) if c.global_threshold
                else (thresholds['payload'],thresholds['time']) for c in cases}
    sources=load_captures(cached/'capture_arrays.pt')
    parts,mapping,nodes=reference_parts(original,sources)
    nominal=list(nominal_segments(parts,mapping,device))
    low=list(low_rate_segments(parts,mapping,device))
    names=[k for k in original['split_audit'] if k!='normal_run_data.txt']
    del sources,parts
    model=open_model(cached/'checkpoint.pt',device)
    threshold=gates['config']['classification_threshold']
    rows={c.name:{'variant':vars(c)} for c in cases}
    for split,segments in (('nominal',nominal),('low_rate',low)):
        encoded=[encode(model,s) for s in segments]
        for c in cases:
            row=classify_case(model,encoded,nodes,c,tau[c.name],threshold,names=names)
            rows[c.name][split]=row
            if c.name in ('full_scan','dual_gate'):
                prior_name='full_scan' if c.name=='full_scan' else 'dual_gate_validation_selected'
                prior=gates['cases'][prior_name][split]['all']
                assert all(row['all'][k]==prior[k] for k in ('frames','tp','fp','fn','tn','cache_reuse_ratio'))
            print(split,c.name,row['all'],flush=True)
        del encoded
        (args.output/f'{split}.json').write_text(json.dumps(rows,indent=2)+'\n')
    timings=benchmark(model,benchmark_windows(low),nodes,cases,tau)
    for name,fields in rows.items():
        fields['timing_on_fixed_low_rate_windows']=timings[name]
    output={'lambda':selected,'source_gate_config':gates['config'],'cases':rows}
    (args.output/'summary.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    main()
