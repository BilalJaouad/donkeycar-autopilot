"""Verify portable arrays, labels, temporal causality and disjoint splits."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def verify(data,check_raw=False):
    audit=json.loads((data/'audit.json').read_text())
    if check_raw and audit.get('prepared_only'):
        raise ValueError('This portable bundle stores RGB photos in images.npy. Raw PNGs remain in the original Windows recording folder; use the standard array/hash verification here.')
    seen=set();sessions=set();counts={}
    for split in ['train','validation','test']+['excluded/'+s for s in audit.get('excluded_scenes',[])]:
        folder=data/split;images=np.load(folder/'images.npy',mmap_mode='r')
        labels=np.load(folder/'labels.npy');mask=np.load(folder/'masks.npy');history=np.load(folder/'history.npy')
        rows=[json.loads(l) for l in (folder/'manifest.jsonl').read_text().splitlines()]
        assert images.shape==(len(rows),64,96,3) and images.dtype==np.uint8
        assert labels.shape==mask.shape==(len(rows),2) and history.shape==(len(rows),3)
        assert (history>=0).all() and (history<len(rows)).all()
        assert np.isfinite(labels).all() and (np.abs(labels)<=1).all()
        assert np.isin(mask,[0,1]).all() and (mask[:,0]==1).all()
        groups={r['session'] for r in rows};assert not groups&sessions;sessions|=groups
        if audit.get('dataset_version')==3:
            expected={split.split('/')[1]} if split.startswith('excluded/') else set(audit['scenes'])
            assert {r['scene'] for r in rows}<=expected
            assert not set(audit['scenes'])&set(audit['excluded_scenes'])
        for i,r in enumerate(rows):
            digest=hashlib.sha256(images[i].tobytes()).hexdigest()
            assert digest==r['sha256'] and digest not in seen;seen.add(digest)
            assert np.isclose(labels[i,0],r['steering'],atol=1e-6)
            if not audit.get('prepared_only'):assert (data/r['image']).is_file()
            if check_raw:
                from PIL import Image
                from .model import preprocess
                with Image.open(data/r['image']) as original:
                    assert np.array_equal(preprocess(np.asarray(original.convert('RGB'))),images[i])
            for j in history[i]:
                assert rows[j]['session']==r['session'] and rows[j]['seconds']<=r['seconds']
            assert history[i,-1]==i
        if audit.get('fresh_only'):
            from collections import defaultdict
            grouped=defaultdict(list)
            for i,r in enumerate(rows):grouped[r['session']].append(i)
            for ids in grouped.values():
                times=np.array([rows[i]['seconds'] for i in ids])
                assert (np.diff(times)>0).all()
                for pos,i in enumerate(ids):
                    if not mask[i,1]:continue
                    nxt=int(np.searchsorted(times,times[pos]+.35))
                    assert nxt<len(ids) and times[nxt]-times[pos]<=.45
                    assert (np.diff(times[pos:nxt+1])<=.5).all()
                    assert np.isclose(labels[i,1],rows[ids[nxt]]['steering'],atol=1e-6)
                    assert all(abs(rows[j]['applied_steering']-rows[j]['steering'])<1e-6 for j in ids[pos:nxt+1])
        counts[split]=len(rows)
    result=dict(ok=True,counts=counts,unique_images=len(seen),sessions=len(sessions),raw_images_verified=check_raw)
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--check-raw',action='store_true');a=p.parse_args();verify(a.data,a.check_raw)
