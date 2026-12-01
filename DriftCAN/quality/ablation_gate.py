"""Ablate the trained detector's drift decision, EMA update and threshold scope."""
import argparse
import ctypes
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from ablation_backbone import low_rate_segments
from causal_quality import TimedIDS
from rerun_quality import score
from timing_stress import reference_parts, sync
from unified_quality import load_captures, prepare_global_splits
from vehicular_ids.models.model import DualStreamIDSConfig

ALPHA=.1
WARMUP=1000
LAMBDA_CANDIDATES=(0.,.1,.25,.5,1.,1.5,2.)
MAX_F1_LOSS=.005
MAX_FPR_INCREASE=.0005


@dataclass(frozen=True)
class Case:
    name: str
    gate: int
    risk_ema: bool = False
    global_threshold: bool = False
    exact_incremental: bool = False
    scale: float = 1.


CASES=(
    Case('full_scan',0),
    Case('exact_incremental',0,exact_incremental=True),
    Case('payload_gate_only',1),
    Case('time_gate_only',2),
    Case('dual_gate',3),
    Case('dual_gate_update_risk_ema',3,risk_ema=True),
    Case('dual_gate_global_threshold',3,global_threshold=True),
)


@dataclass
class Encoded:
    ids: np.ndarray
    dt: np.ndarray
    labels: np.ndarray
    fused: np.ndarray
    payload: np.ndarray


def load_kernel(path=None):
    lib=ctypes.CDLL(str(path or Path(__file__).with_name('gate_ablation.so')))
    fn=lib.gate_ablation
    f32=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    i64=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    u8=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
    fn.argtypes=[f32,f32,f32,i64,ctypes.c_int64,ctypes.c_int,ctypes.c_int,f32,f32,
        ctypes.c_float,ctypes.c_int,ctypes.c_int,ctypes.c_bool,ctypes.c_bool,
        f32,f32,u8,ctypes.POINTER(ctypes.c_int64)]
    fn.restype=None
    return fn


@torch.inference_mode()
def encode(model,segment,batch=16384):
    values={'h_node_fused':[],'h_payload':[]}
    for start in range(0,len(segment.y),batch):
        part=slice(start,start+batch)
        output=model.encode_node_features(segment.payload[part],segment.dt[part])
        for key in values:
            values[key].append(output[key].cpu().numpy())
    return Encoded(
        np.ascontiguousarray(segment.node.cpu().numpy(),dtype=np.int64),
        np.ascontiguousarray(segment.dt.cpu().numpy().reshape(-1),dtype=np.float32),
        segment.y.cpu().numpy(),
        *(np.concatenate(values[key]) for key in ('h_node_fused','h_payload'))
    )


def profile(clean,nodes):
    assert np.count_nonzero(clean.labels)==0
    counts=np.bincount(clean.ids,minlength=nodes)
    denom=np.maximum(counts,1)
    stds=[]
    for col in [*clean.payload.T,clean.dt]:
        x=col.astype(np.float64)
        mean=np.bincount(clean.ids,weights=x,minlength=nodes)/denom
        mean2=np.bincount(clean.ids,weights=x*x,minlength=nodes)/denom
        stds.append(np.sqrt(np.maximum(mean2-mean**2,0)))
    payload=np.mean(stds[:-1],axis=0)
    time=stds[-1]
    valid=counts>=2
    node_thresholds=tuple(np.maximum(np.where(valid,3*std,0),1e-6).astype(np.float32)
                          for std in (payload,time))
    global_thresholds=tuple(np.full(nodes,max(float(th[valid].mean()),1e-6),np.float32)
                            for th in node_thresholds)
    return node_thresholds,global_thresholds,counts


@torch.inference_mode()
def replay(model,encoded,nodes,case,thresholds,incremental,warmup=WARMUP):
    kernel=load_kernel()
    p,t=(np.ascontiguousarray(v*case.scale,dtype=np.float32) for v in thresholds)
    device=next(model.parameters()).device
    output=[]
    masks=[]
    total_scans=0
    for seg in encoded:
        neighbor=np.empty_like(seg.fused)
        current=np.empty_like(seg.fused)
        reused=np.empty(len(seg.ids),dtype=np.uint8)
        scans=ctypes.c_int64(0)
        kernel(seg.fused,seg.payload,seg.dt,seg.ids,len(seg.ids),nodes,seg.fused.shape[1],
               p,t,ALPHA,warmup,case.gate,case.risk_ema,incremental,neighbor,current,reused,ctypes.byref(scans))
        total_scans+=scans.value
        masks.append(reused.astype(bool))
        for start in range(0,len(seg.ids),16384):
            part=slice(start,start+16384)
            a=torch.from_numpy(neighbor[part]).to(device)
            b=torch.from_numpy(current[part]).to(device)
            logits=model.classify_embeddings(model.gnn.lin_l(a)+model.gnn.lin_r(b))
            output.append((logits[:,1]-logits[:,0]).cpu().numpy())
    return np.concatenate(output),np.concatenate(masks),total_scans


def classify_case(model,encoded,nodes,case,thresholds,threshold,names=()):
    # Exact max updates accelerate logical replay without altering gate decisions.
    margins,reused,_=replay(model,encoded,nodes,case,thresholds,incremental=True)
    labels=np.concatenate([s.labels for s in encoded])
    positive=labels==1
    def metrics(y,m,safe):
        row=score(y,m,threshold)
        row['cache_reuse_ratio']=float(safe.mean())
        row['attack_cache_reuse_ratio']=float(safe[y==1].mean())
        return row
    out={'all':metrics(labels,margins,reused),'per_attack':{}}
    start=len(encoded[0].ids)
    for name,seg in zip(names,encoded[1:]):
        end=start+len(seg.ids)
        out['per_attack'][name]=metrics(labels[start:end],margins[start:end],reused[start:end])
        start=end
    assert not names or start==len(labels)
    return out


def benchmark_windows(segments):
    from dataclasses import replace
    windows=[]
    for segment in segments:
        start=(len(segment.y)-16384)//2
        assert start>=0
        part=slice(start,start+16384)
        ids=segment.node[part]
        first=np.unique(ids.cpu().numpy(),return_index=True)[1]
        dt=segment.dt[part].clone()
        dt[torch.from_numpy(first).to(dt.device)]=0.
        windows.append(replace(segment,node=ids,dt=dt,payload=segment.payload[part],y=segment.y[part]))
    return windows


def benchmark(model,windows,nodes,cases,thresholds_by_name):
    device=next(model.parameters()).device
    stats={c.name:[] for c in cases}
    reports={}
    preencoded=[encode(model,s) for s in windows]
    full=None
    for case in cases:
        ts=thresholds_by_name[case.name]
        start=replay(model,preencoded,nodes,case,ts,incremental=case.exact_incremental)
        opt=replay(model,preencoded,nodes,case,ts,incremental=True)
        np.testing.assert_array_equal(start[0],opt[0])
        np.testing.assert_array_equal(start[1],opt[1])
        if case.name=='full_scan':
            full=start[0]
        if case.name=='exact_incremental':
            np.testing.assert_array_equal(start[0],full)
        reports[case.name]={'frames':len(start[0]),'full_scans':start[2],
            'cache_ratio':float(start[1].mean()),'window_identical_to_full':bool(np.array_equal(start[0],full))}
    for order in (cases,cases[::-1],cases):
        for case in order:
            sync(device)
            start=perf_counter()
            buffers=[encode(model,s) for s in windows]
            replay(model,buffers,nodes,case,thresholds_by_name[case.name],incremental=case.exact_incremental)
            sync(device)
            stats[case.name].append(perf_counter()-start)
    baseline=median(stats['full_scan'])
    for name,r in reports.items():
        seconds=median(stats[name])
        r.update(seconds=seconds,speedup=baseline/seconds,
                 milliseconds_per_frame=1000*seconds/r['frames'],
                 full_scan_avoidance=1-r['full_scans']/r['frames'])
    return reports


def verify_original_engine():
    from causal_quality import Segment
    from vehicular_ids.engines.inference import GatedInkStreamEngine
    import copy
    rng=np.random.default_rng(12)
    nodes=4
    model=TimedIDS(DualStreamIDSConfig(hidden_dim=32)).eval()
    ids=torch.arange(96)%nodes
    by_node=torch.from_numpy(rng.random((nodes,1,8),dtype=np.float32))
    payload=by_node[ids].clone()
    payload[32::7]=1.-payload[32::7]
    dt=torch.full((96,1),.002)
    dt[35::7]=.025
    seg=Segment(ids,payload,dt,torch.zeros(96,dtype=torch.long))
    e=encode(model,seg)
    p=np.full(nodes,.1,dtype=np.float32)
    t=np.full(nodes,.003,dtype=np.float32)
    engine=GatedInkStreamEngine(copy.deepcopy(model),torch.from_numpy(p),torch.from_numpy(t),nodes,
        warmup_steps=8,alpha=ALPHA,lambda_gate=1.,enable_local_update=False,device=torch.device('cpu'))
    idx=torch.arange(nodes)
    edges=torch.stack((idx.repeat_interleave(nodes),idx.repeat(nodes)))
    actual=[]
    decisions=[]
    for i in range(len(ids)):
        r=engine.process_frame(int(ids[i]),payload[i],float(i)*.01,edges,dt[i].reshape(1,1))
        actual.append(float(r.logits[0,1]-r.logits[0,0]))
        decisions.append(r.used_cached_gnn)
    margins,safe,_=replay(model,[e],nodes,Case('validation',3),(p,t),incremental=True,warmup=8)
    np.testing.assert_array_equal(safe,decisions)
    np.testing.assert_allclose(margins,actual,rtol=1e-5,atol=2e-6)
    assert 0 < sum(decisions) < len(decisions)
    return {'frames':len(ids),'same_cache_branches':True,'cached_frames':sum(decisions),
        'max_abs_logit_margin_difference':float(np.max(np.abs(margins-actual)))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    parity=verify_original_engine()
    print('ORIGINAL ENGINE PARITY',parity,flush=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cached=Path('results/extended_metrics')
    prior=json.loads((cached/'summary.json').read_text())['rows']['Car-Hacking unified']
    sources=load_captures(cached/'capture_arrays.pt')
    splits,nodes,split_audit,names,_,_=prepare_global_splits(sources,device)
    assert split_audit==prior['split_audit']
    train,val,nominal=splits
    parts,remap,stress_nodes=reference_parts(prior,sources)
    assert nodes==stress_nodes
    low=list(low_rate_segments(parts,remap,device))
    model=TimedIDS(DualStreamIDSConfig(hidden_dim=32)).to(device)
    model.load_state_dict(torch.load(cached/'checkpoint.pt',map_location=device,weights_only=True))
    model.eval()
    clean=encode(model,train[0])
    node_tau,global_tau,counts=profile(clean,nodes)
    threshold=prior['test']['threshold']
    ev=[encode(model,s) for s in val]
    del parts,sources,splits,train,val,clean
    anchor=classify_case(model,ev,nodes,CASES[0],node_tau,threshold)['all']
    rows=[]
    for scale in LAMBDA_CANDIDATES:
        r=classify_case(model,ev,nodes,Case('sweep',3,scale=scale),node_tau,threshold)['all']
        r['lambda']=scale
        r['within_loss_budget']=(r['f1']>=anchor['f1']-MAX_F1_LOSS and
                                r['fpr']<=anchor['fpr']+MAX_FPR_INCREASE)
        rows.append(r)
        print('VALIDATION LAMBDA',scale,r['f1'],r['fpr'],r['cache_reuse_ratio'],r['within_loss_budget'],flush=True)
    selected=max((r for r in rows if r['within_loss_budget']),key=lambda r:(r['cache_reuse_ratio'],r['f1']))
    cases=CASES if selected['lambda']==1 else (*CASES,Case('dual_gate_validation_selected',3,scale=selected['lambda']))
    tau={c.name:global_tau if c.global_threshold else node_tau for c in cases}
    windows=benchmark_windows(low)
    del ev
    np.savez(args.output/'thresholds.npz',payload=node_tau[0],time=node_tau[1],
             global_payload=global_tau[0],global_time=global_tau[1],normal_counts=counts)
    config={'sigma':3.,'alpha':ALPHA,'warmup_per_segment':WARMUP,'fixed_lambda':1.,
            'selected_lambda':selected['lambda'],'validation_max_f1_drop':MAX_F1_LOSS,
            'validation_max_fpr_increase':MAX_FPR_INCREASE,'classification_threshold':threshold,
            'valid_normal_ids':int((counts>=2).sum()),'profiling_frames':int(counts.sum()),
            'original_engine_check':parity,'validation_full':anchor,'validation_sweep':rows}
    (args.output/'config_and_validation.json').write_text(json.dumps(config,indent=2)+'\n')
    results={c.name:{'variant':c.__dict__} for c in cases}
    for split,segments in (('nominal',nominal),('low_rate',low)):
        encoded=[encode(model,s) for s in segments]
        for c in cases:
            result=classify_case(model,encoded,nodes,c,tau[c.name],threshold,names)
            metrics=result['all']
            if c.name=='full_scan':
                expected=prior['test'] if split=='nominal' else json.loads(
                    Path('results/low_rate_complete/summary.json').read_text()
                )['cases']['Car-Hacking unified']['metrics']
                assert all(metrics[k]==expected[k] for k in ('tp','tn','fp','fn'))
            if c.name=='exact_incremental':
                assert metrics==results['full_scan'][split]['all']
            results[c.name][split]=result
            print('GATE',split,c.name,'F1',metrics['f1'],'AUC',metrics['auroc'],'FPR',metrics['fpr'],
                  'cache',metrics['cache_reuse_ratio'],'attack_cache',metrics['attack_cache_reuse_ratio'],flush=True)
        del encoded
        (args.output/f'{split}.json').write_text(json.dumps(results,indent=2)+'\n')
    measured=benchmark(model,windows,nodes,cases,tau)
    for name,result in results.items():
        result['timing_on_fixed_low_rate_windows']=measured[name]
    (args.output/'summary.json').write_text(json.dumps({'config':config,'cases':results},indent=2)+'\n')
    print('GATE BENCHMARK DONE',flush=True)


if __name__=='__main__':
    main()
