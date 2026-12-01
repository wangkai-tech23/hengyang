"""Measure full replays with the identical encoding and prediction path as ablation B."""
import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import ablation_gate as gate
from finalize_ablation import nominal_segments
from causal_quality import Segment
from gate_main_tables import SEED, retain_low_rate, summarize_group
from rerun_quality import read_rss_mib
from timing_stress import open_model, reference_parts, sync
from unified_quality import load_captures

BATCH=16384


def prepare_rate(parts,remap):
    iterator=iter(nominal_segments(parts,remap,torch.device('cpu')))
    for _ in parts:
        t=perf_counter()
        segment=next(iterator)
        yield segment,perf_counter()-t


def timed(model,segment,prep,node_count,device,case,tau):
    sync(device)
    start=perf_counter()
    gpu=replace(segment,node=segment.node.to(device),payload=segment.payload.to(device),
                dt=segment.dt.to(device),y=segment.y.to(device))
    data=gate.encode(model,gpu,batch=BATCH)
    margins,safe,scans=gate.replay(model,[data],node_count,case,tau,incremental=False)
    sync(device)
    detect=perf_counter()-start
    reuse=int(safe.sum())
    assert reuse+scans==len(segment.y)
    return {'seconds':np.array([prep,detect]),'labels':data.labels,'margins':margins,'reused':reuse}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    original_kernel=gate.load_kernel
    gate.load_kernel=lambda:original_kernel(Path(__file__).with_name('gate_ablation_benchmark.so'))
    print('kernel parity',gate.verify_original_engine(),flush=True)
    d=Path('results/midterm_ablation')
    config=json.loads((d/'final_matched/summary.json').read_text())
    expected=config['cases']['dual_gate']['low_rate']
    threshold=config['source_gate_config']['classification_threshold']
    chosen=config['lambda']
    assert chosen==.5
    t=np.load(d/'gate/thresholds.npz')
    tau=(t['payload'],t['time'])
    nodes=len(tau[0])
    cached=Path('results/extended_metrics')
    model=open_model(cached/'checkpoint.pt',device)
    cases={False:gate.Case('full_scan',0),True:gate.Case('dual_gate',3,scale=chosen)}
    warm=Segment(torch.zeros(BATCH,dtype=torch.long),torch.zeros(BATCH,1,8),
                 torch.zeros(BATCH,1),torch.zeros(BATCH,dtype=torch.long))
    for mode in cases:
        timed(model,warm,0.,nodes,device,cases[mode],tau)
    sync(device)
    del warm
    gc.collect()
    rss=read_rss_mib()
    original=json.loads((cached/'summary.json').read_text())['rows']['Car-Hacking unified']
    sources=load_captures(cached/'capture_arrays.pt')
    parts,remap,actual_nodes=reference_parts(original,sources)
    assert nodes==actual_nodes
    parts=retain_low_rate(parts)
    del sources
    names=['normal',*(k for k in original['split_audit'] if k!='normal_run_data.txt')]
    assert sum(len(p[3]) for p in parts)==3455598
    runs={False:[],True:[]}
    print('START paired full replay',BATCH,flush=True)
    for pass_index,order in enumerate(((False,True),(True,False),(False,True)),1):
        for mode in order:
            rr=[timed(model,s,prep,nodes,device,cases[mode],tau)
                for s,prep in prepare_rate(parts,remap)]
            if runs[mode]:
                for seg,old in zip(rr,runs[mode][0]):
                    np.testing.assert_array_equal(seg['margins'],old['margins'])
                    assert seg['reused']==old['reused']
            runs[mode].append(rr)
            timings={str(k):[[{'seconds':r['seconds'].tolist(),'reused':r['reused']}
                             for r in pass_rows] for pass_rows in v] for k,v in runs.items()}
            (args.output/'timings.json').write_text(json.dumps(timings,indent=2)+'\n')
            print('PASS',pass_index,'GATED' if mode else 'FULL',sum(r['seconds'][1] for r in rr),
                  'reused',sum(r['reused'] for r in rr),flush=True)
        if pass_index==1:
            summarize_group(names,runs,rss,threshold,expected)
            print('Ablation B matches all confusion and cache counts',flush=True)
    rows=summarize_group(names,runs,rss,threshold,expected)
    result={'lambda':chosen,'batch':BATCH,'repeats':3,'seed':SEED,'scope':'unified model and four held-out attack bands',
            'reference':'same model and same full max scan kernel, gate off',
            'graph_scan':'entire node max scan, SIMD across channels, same for both modes',
            'benchmark':'same encoder and gate path as matched ablation B; physical full scans when risk',
            'verified_against_ablation_b':True,'rows':rows}
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('MATCHED TABLES DONE',flush=True)


if __name__=='__main__':
    main()
