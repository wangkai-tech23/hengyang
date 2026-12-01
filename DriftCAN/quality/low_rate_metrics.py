"""Complete the low-rate test table with matched full-scan comparisons."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from rerun_quality import ATTACKS, score
from timing_stress import Replay, open_model, reference_parts, test_stream, warm_model
from unified_quality import load_captures

SEED = 2026


def evaluate(replay, parts, remap, batch, threshold, previous):
    stats = {False: [], True: []}
    for order in ((False,True),(True,False),(False,True)):
        results = {}
        for mode in order:
            labels, margins, times, scans = test_stream(
                replay, parts, remap, batch, seed=SEED, incremental=mode
            )
            stats[mode].append(times)
            results[mode] = (labels,margins,scans)
        np.testing.assert_array_equal(results[True][0],results[False][0])
        np.testing.assert_array_equal(results[True][1],results[False][1])
    labels,margins,scans = results[True]
    metrics = score(labels,margins,threshold)
    for key in ('frames','tp','fp','fn','tn'):
        assert metrics[key]==previous[key], (key,metrics[key],previous[key])
    assert results[False][2]==len(labels)
    process,detect = (median(column) for column in zip(*stats[True]))
    full_detect = median(row[1] for row in stats[False])
    return {
        'metrics': metrics,
        'efficiency': {
            'pruning_ratio': 1-scans/len(labels),
            'detection_speedup_vs_full_scan': full_detect/detect,
            'processing_ms_per_message': process*1000/len(labels),
            'detection_ms_per_message': detect*1000/len(labels),
            'inference_ms_per_message': (process+detect)*1000/len(labels),
            'full_scans': len(labels), 'incremental_scans': scans,
            'bitwise_identical_scores': True,
        },
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    old=Path('results/extended_metrics')
    reference=json.loads(Path('results/rep_timing_reference/summary.json').read_text())
    original=json.loads((old/'summary.json').read_text())['rows']
    checkpoints={name:Path('results')/f'{name}_full'/'checkpoint.pt' for name in ATTACKS}
    checkpoints['Car-Hacking unified']=old/'checkpoint.pt'
    batch=512
    deployment={}
    for name,checkpoint in checkpoints.items():
        deployment[name]=warm_model(checkpoint,device,batch)
    sources=load_captures(old/'capture_arrays.pt')
    rows={}
    for name,checkpoint in checkpoints.items():
        parts,remap,nodes=reference_parts(original[name],sources)
        replay=Replay(open_model(checkpoint,device),nodes,device)
        previous=reference[name]['low_rate_stress']
        row=evaluate(replay,parts,remap,batch,previous['threshold'],previous)
        row['efficiency']['deployment_rss_mib']=deployment[name]
        rows[name]=row
        filename=name.replace(' ','_')+'.json'
        (args.output/filename).write_text(json.dumps(row,indent=2)+'\n')
        print(name,row,flush=True)
    output={'seed':SEED,'attack_keep_probability':0.25,'batch_size':batch,'repeats':3,'cases':rows}
    (args.output/'summary.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    main()
