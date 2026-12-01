"""Rebuild thesis main tables for dual drift gating rather than incremental max."""
import argparse
import ctypes
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ablation_gate import ALPHA, WARMUP
from rerun_quality import read_rss_mib, score
from timing_stress import Replay, open_model, reference_parts, sync
from unified_quality import load_captures

SEED=2026
BATCH=512


def load_gate_kernel():
    lib=ctypes.CDLL(str(Path(__file__).with_name('gate_chunk.so')))
    kernel=lib.gate_chunk
    f32=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    i64=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    u8=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
    kernel.argtypes=[f32,f32,f32,i64,ctypes.c_int64,ctypes.c_int,ctypes.c_int,f32,f32,
        ctypes.c_float,ctypes.c_int,ctypes.c_int,ctypes.c_bool,ctypes.c_bool,f32,f32,u8,
        ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,f32,f32,f32,f32,u8]
    kernel.restype=None
    return kernel


class GateReplay(Replay):
    def __init__(self,model,nodes,device,payload_tau,time_tau):
        super().__init__(model,nodes,device)
        self.kernel=load_gate_kernel()
        self.payload_tau=np.ascontiguousarray(payload_tau,dtype=np.float32)
        self.time_tau=np.ascontiguousarray(time_tau,dtype=np.float32)

    def reset(self):
        super().reset()
        self.ema_payload=np.zeros_like(self.state)
        self.ema_dt=np.zeros(self.nodes,dtype=np.float32)
        self.seen=np.zeros(self.nodes,dtype=np.uint8)
        self.processed=0

    @torch.inference_mode()
    def detect(self,prepared,gated):
        ids,dt,payload=prepared
        encoded=self.model.encode_node_features(payload.to(self.device),dt.to(self.device))
        fused=np.ascontiguousarray(encoded['h_node_fused'].cpu().numpy())
        hp=np.ascontiguousarray(encoded['h_payload'].cpu().numpy()) if gated else fused
        neighbor=np.empty_like(fused)
        current=np.empty_like(fused)
        reused=np.empty(len(ids),dtype=np.uint8)
        scans=ctypes.c_int64()
        self.kernel(fused,hp,dt.numpy().reshape(-1),ids,len(ids),self.nodes,self.width,
                    self.payload_tau,self.time_tau,ALPHA,WARMUP,3 if gated else 0,
                    False,False,neighbor,current,reused,ctypes.byref(scans),self.processed,
                    self.state,self.peak,self.ema_payload,self.ema_dt,self.seen)
        self.processed+=len(ids)
        a=torch.from_numpy(neighbor).to(self.device)
        b=torch.from_numpy(current).to(self.device)
        output=self.model.classify_embeddings(self.model.gnn.lin_l(a)+self.model.gnn.lin_r(b))
        return output,scans.value,reused


def retain_low_rate(parts):
    rng=np.random.default_rng(SEED)
    retained=[]
    for ids,ts,payload,y in parts:
        ix=np.flatnonzero((y==0)|(rng.random(len(y))<.25))
        retained.append((ids[ix],ts[ix],payload[torch.from_numpy(ix)],y[ix]))
    return retained


def replay_segment(replay,part,remap,gated):
    replay.reset()
    ids,ts,payload,y=part
    times=np.zeros(2)
    margins=[]
    reused=0
    scans=0
    for start in range(0,len(y),BATCH):
        sl=slice(start,start+BATCH)
        t=perf_counter()
        prepared=replay.prepare(remap[ids[sl]],ts[sl],payload[sl])
        times[0]+=perf_counter()-t
        sync(replay.device)
        t=perf_counter()
        logits,count,mask=replay.detect(prepared,gated)
        sync(replay.device)
        times[1]+=perf_counter()-t
        margins.append((logits[:,1]-logits[:,0]).cpu().numpy())
        scans+=count
        reused+=int(mask.sum())
    assert scans+reused==len(y)
    return {'seconds':times,'labels':y,'margins':np.concatenate(margins),'reused':reused}


def summarize_group(names,runs,rss,threshold,expected):
    fast=runs[True]
    slow=runs[False]
    groups={name:[i] for i,name in enumerate(names) if name!='normal'}
    groups['ALL']=list(range(len(names)))
    results={}
    for name,indices in groups.items():
        labels=np.concatenate([fast[0][i]['labels'] for i in indices])
        margins=np.concatenate([fast[0][i]['margins'] for i in indices])
        n=len(labels)
        reuse=sum(fast[0][i]['reused'] for i in indices)
        old=expected['all'] if name=='ALL' else expected['per_attack'][name]
        metrics=score(labels,margins,threshold)
        checks={key:metrics[key]-old[key] for key in ('frames','tp','tn','fp','fn')}
        checks['cache_reused_frames']=reuse-round(n*old['cache_reuse_ratio'])
        assert all(v==0 for v in checks.values()),(name,checks)
        metrics['balanced_accuracy']=(metrics['recall']+1-metrics['fpr'])/2
        metrics['partial_auc_at_fpr_0_001']=float(roc_auc_score(labels,margins,max_fpr=.001))
        tpr=.01*metrics['recall']
        metrics['estimated_precision_at_attack_fraction_0_01']=tpr/(tpr+.99*metrics['fpr'])
        durations={mode:[sum((r[i]['seconds'] for i in indices),np.zeros(2)) for r in rr]
                   for mode,rr in runs.items()}
        prep,detect=(median(column) for column in zip(*durations[True]))
        baseline_detect=median(d[1] for d in durations[False])
        metrics['cache_reused_frames']=reuse
        efficiency={'pruning_ratio':reuse/n,'detection_speedup':baseline_detect/detect,
           'processing_ms_per_message':1000*prep/n,'detection_ms_per_message':1000*detect/n,
           'inference_ms_per_message':1000*(prep+detect)/n,'deployment_rss_mib':rss}
        results[name]={'metrics':metrics,'efficiency':efficiency}
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=Path('results/midterm_ablation')
    matched=json.loads((d/'final_matched/summary.json').read_text())
    chosen=matched['lambda']
    assert chosen==.5
    previous=matched['cases']['dual_gate']['low_rate']
    tau=np.load(d/'gate/thresholds.npz')
    cached=Path('results/extended_metrics')
    model=open_model(cached/'checkpoint.pt',device)
    engine=GateReplay(model,len(tau['payload']),device,tau['payload']*chosen,tau['time']*chosen)
    warm=(np.zeros(BATCH,dtype=np.int64),torch.zeros(BATCH,1),torch.zeros(BATCH,1,8))
    for gated in (False,True):
        for _ in range(5):
            engine.detect(warm,gated)
    sync(device)
    del warm
    gc.collect()
    rss=read_rss_mib()
    original=json.loads((cached/'summary.json').read_text())['rows']['Car-Hacking unified']
    sources=load_captures(cached/'capture_arrays.pt')
    parts,remap,nodes=reference_parts(original,sources)
    assert nodes==engine.nodes
    parts=retain_low_rate(parts)
    del sources
    names=['normal',*(k for k in original['split_audit'] if k!='normal_run_data.txt')]
    assert sum(len(part[3]) for part in parts)==3455598
    print('START paired full replay',sum(len(p[3]) for p in parts),'BATCH',BATCH,flush=True)
    runs={False:[],True:[]}
    for pass_index,order in enumerate(((False,True),(True,False),(False,True)),1):
        for gated in order:
            report=[replay_segment(engine,part,remap,gated) for part in parts]
            if runs[gated]:
                for seg,prior in zip(report,runs[gated][0]):
                    np.testing.assert_array_equal(seg['margins'],prior['margins'])
                    assert seg['reused']==prior['reused']
            runs[gated].append(report)
            print('PASS',pass_index,'GATED' if gated else 'FULL',float(sum(r['seconds'][1] for r in report)),
                  'reused',sum(r['reused'] for r in report),flush=True)
    threshold=matched['source_gate_config']['classification_threshold']
    rows=summarize_group(names,runs,rss,threshold,previous)
    output={'lambda':chosen,'sigma':3,'alpha':ALPHA,'warmup':WARMUP,'batch':BATCH,'repeats':3,'seed':SEED,
      'path':'dual drift EMA gate with risk EMA freeze and full max scan when cache is not reused',
      'reference':'same trained classifier with full max scan on every frame',
      'per_attack_rows':'attack time bands of one unified classifier; ALL also includes standalone normal test',
      'benchmark':'stateful factorized GraphSAGE replay; shared forward, synchronized per stage',
      'verified_against_matched_ablation':True,'rows':rows}
    (args.output/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    print('MATCHED TABLES DONE',flush=True)


if __name__=='__main__':
    main()
