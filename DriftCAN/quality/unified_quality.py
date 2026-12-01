"""Deduplicate shared Car-Hacking frames before the full-attack evaluation."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from rerun_quality import (ATTACKS, SOURCES, TimedIDS, DualStreamIDSConfig,
                           CarHackingCANDataset, build_segment, evaluate, score,
                           set_seed, split_capture, train_all)


def merge_attack_captures(captures):
    keys = np.empty(sum(map(len,captures)), dtype=[
        ('timestamp','<f8'), ('id','<i8'), ('payload','<u8')
    ])
    label_bits = np.empty(len(keys), np.uint8)
    original_role = np.zeros(len(keys), np.uint8)
    bands = []
    offset = 0
    for i,(attack, source) in enumerate(zip(ATTACKS,captures)):
        parts,views = split_capture(source,False,False)
        bands.append((
            attack, views[0]['first_timestamp'], views[0]['last_timestamp'],
            views[1]['first_timestamp'], views[1]['last_timestamp'],
            views[2]['first_timestamp'], views[2]['last_timestamp']
        ))
        old_parts,_ = split_capture(source,False,True)
        rows = slice(offset,offset+len(source))
        keys['timestamp'][rows] = source.timestamps.numpy().reshape(-1)
        keys['id'][rows] = source.node_idx.numpy()
        payload = (source.payload_raw.numpy().reshape(-1,8)*255).round().astype(np.uint8)
        keys['payload'][rows] = np.ascontiguousarray(payload).view('<u8').reshape(-1)
        label_bits[rows] = source.labels.numpy() * (1<<i)
        for role,part in enumerate(old_parts):
            original_role[offset+part.start:offset+part.stop] = 1<<role
        offset += len(source)
    order = keys.argsort(order=['timestamp','id','payload'],kind='stable')
    sorted_keys = keys[order]
    start = np.concatenate(([0],np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1])+1))
    merged = sorted_keys[start]
    bits = np.bitwise_or.reduceat(label_bits[order],start)
    votes = np.bitwise_or.reduceat(original_role[order],start)
    has_positive = bits!=0
    assert not np.any((bits & (bits-1)) != 0), 'A frame was assigned two attack types'
    audit = {
        'original_attack_file_rows': len(keys), 'unique_attack_file_frames': len(merged),
        'duplicate_rows_removed': len(keys)-len(merged),
        'naive_train_test_shared_frames': int(np.count_nonzero((votes & 5)==5)),
        'naive_multi_split_shared_frames': int(np.count_nonzero((votes & (votes-1))!=0)),
    }
    print('Dedup audit',audit,flush=True)
    raw = np.ascontiguousarray(merged['payload']).view(np.uint8).reshape(-1,1,8)
    combined = SimpleNamespace(
        timestamps=torch.from_numpy(merged['timestamp'].copy()).view(-1,1),
        node_idx=torch.from_numpy(merged['id'].copy()),
        payload_raw=torch.from_numpy(raw).float().div_(255.),
        labels=torch.from_numpy(has_positive.astype(np.int64)),
    )
    return combined,bands,bits,audit


def prepare_global_splits(sources, device):
    normal, *captures = sources
    stream,bands,bits,dedup = merge_attack_captures(captures)
    ts = stream.timestamps.view(-1).numpy()
    normal_ts = normal.timestamps.view(-1)
    assert normal_ts[0] > ts[-1]+1 or normal_ts[-1]+1 < ts[0]
    ordered = sorted(bands,key=lambda b:b[1])
    boundaries = [float('-inf')]
    for before,after in zip(ordered,ordered[1:]):
        assert before[-1]+1 < after[1], 'Attack intervals overlap'
        boundaries.append((before[-1]+after[1])*.5)
    boundaries.append(float('inf'))
    remap = torch.arange(normal.num_nodes)
    normal_parts, normal_audit = split_capture(normal,True,True)
    splits = [[build_segment(normal,part,remap,device)] for part in normal_parts[:2]]
    started = perf_counter()
    splits.append([build_segment(normal,normal_parts[2],remap,device)])
    test_prep = perf_counter()-started
    audit = {SOURCES[0]:normal_audit}
    names = []
    previous_end = None
    for i,band in enumerate(ordered):
        name,_,train_end,val_start,val_end,test_start,_ = band
        floor,ceil = boundaries[i]+.5,boundaries[i+1]-.5
        time_ranges = ((floor,train_end),(val_start,val_end),(test_start,ceil))
        audit[name] = []
        names.append(name)
        for role,(low,high) in enumerate(time_ranges):
            start = int(np.searchsorted(ts,low,'right' if role == 0 else 'left'))
            end = int(np.searchsorted(ts,high,'right'))
            assert start < end and (previous_end is None or ts[start] > previous_end+1)
            previous_end = float(ts[end-1])
            part = slice(start,end)
            labels = bits[part]
            expected_label = 1<<ATTACKS.index(name)
            assert not np.any((labels!=0)&(labels!=expected_label))
            attacks = int(np.count_nonzero(labels))
            assert 0 < attacks < len(labels)
            started = perf_counter()
            splits[role].append(build_segment(stream,part,remap,device))
            if role==2:
                test_prep += perf_counter()-started
            audit[name].append({
                'split': ('train','validation','test')[role],
                'first_row': start,'last_row':end-1,
                'first_timestamp':float(ts[start]),'last_timestamp':float(ts[end-1]),
                'normal':len(labels)-attacks,'attack':attacks,
            })
    assigned = sum(len(piece.y) for pieces in splits for piece in pieces)
    dedup.update(unique_frames_including_separate_normal=len(stream.labels)+len(normal),
                 unused_gap_frames=len(stream.labels)+len(normal)-assigned,
                 frame_key=['float64 timestamp','CAN ID','normalized 8-byte payload'],
                 split_method='common chronological time bands with 1-second embargoes',
                 verified_disjoint=True)
    return splits,normal.num_nodes,audit,names,test_prep,dedup


class CaptureArrays(SimpleNamespace):
    def __len__(self):
        return len(self.labels)


def load_captures(cache):
    inputs=[Path('data/car-hacking')/filename for filename in SOURCES]
    version=[(p.stat().st_size,p.stat().st_mtime_ns) for p in inputs]
    if cache.exists():
        stored=torch.load(cache,map_location='cpu',weights_only=True)
        if stored['version']==version:
            return [CaptureArrays(**d) for d in stored['captures']]
    sources=CarHackingCANDataset.from_shared_captures(inputs)
    keys=('timestamps','node_idx','payload_raw','labels','num_nodes')
    data=[{key:getattr(s,key) for key in keys} for s in sources]
    temp=cache.with_suffix('.tmp')
    torch.save({'version':version,'captures':data},temp)
    temp.replace(cache)
    return sources


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=1536)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--checkpoint',type=Path)
    args=p.parse_args()
    output=args.output
    set_seed(7)
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    start=perf_counter()
    sources=load_captures(output/'capture_arrays.pt')
    parse_seconds=perf_counter()-start
    print('Parsed',sum(map(len,sources)),round(parse_seconds,3),flush=True)
    splits,nodes,audit,names,prep,dedup=prepare_global_splits(sources,device)
    train,val,test=splits
    del sources,splits
    (output/'unified_split_audit.json').write_text(json.dumps({
        'captures':dedup,'split':audit},indent=2)+'\n')
    print('Verified disjoint unified counts',
          [sum(len(s.y) for s in split) for split in (train,val,test)],flush=True)
    model=TimedIDS(DualStreamIDSConfig(hidden_dim=32)).to(device)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint,map_location=device,weights_only=True))
    else:
        train_all(model,train,val,nodes,args.batch_size,args.epochs,output)
    del train
    row,labels,margins=evaluate(model,val,test,nodes,args.batch_size,audit)
    row['efficiency']['test_preprocessing_seconds']=prep
    row['capture_dedup_audit']=dedup
    row['per_attack_time_band']={}
    left=len(test[0].y)
    for name,seg in zip(names,test[1:]):
        right=left+len(seg.y)
        row['per_attack_time_band'][name]=score(labels[left:right],margins[left:right],row['test']['threshold'])
        left=right
    (output/'unified.json').write_text(json.dumps(row,indent=2)+'\n')
    rows={name:json.loads((output/f'{name}.json').read_text()) for name in ATTACKS}
    rows['Car-Hacking unified']=row
    (output/'summary.json').write_text(json.dumps({
        'raw_capture_parse_seconds':parse_seconds,'rows':rows},indent=2)+'\n')
    print('Car-Hacking unified',row['test'],flush=True)


if __name__=='__main__':
    main()
