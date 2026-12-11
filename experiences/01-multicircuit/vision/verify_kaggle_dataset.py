"""Verify portable arrays, labels, temporal causality and disjoint splits."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def verify(data):
    seen=set();sessions=set();counts={}
    for split in ('train','validation','test'):
        folder=data/split;images=np.load(folder/'images.npy',mmap_mode='r')
        labels=np.load(folder/'labels.npy');mask=np.load(folder/'masks.npy');history=np.load(folder/'history.npy')
        rows=[json.loads(l) for l in (folder/'manifest.jsonl').read_text().splitlines()]
        assert images.shape==(len(rows),64,96,3) and images.dtype==np.uint8
        assert labels.shape==mask.shape==(len(rows),2) and history.shape==(len(rows),3)
        assert np.isfinite(labels).all() and (np.abs(labels)<=1).all()
        assert np.isin(mask,[0,1]).all() and (mask[:,0]==1).all()
        groups={r['session'] for r in rows};assert not groups&sessions;sessions|=groups
        for i,r in enumerate(rows):
            digest=hashlib.sha256(images[i].tobytes()).hexdigest()
            assert digest==r['sha256'] and digest not in seen;seen.add(digest)
            assert np.isclose(labels[i,0],r['steering'],atol=1e-6)
            assert (data/r['image']).is_file()
            for j in history[i]:
                assert rows[j]['session']==r['session'] and rows[j]['seconds']<=r['seconds']
            assert history[i,-1]==i
        counts[split]=len(rows)
    result=dict(ok=True,counts=counts,unique_images=len(seen),sessions=len(sessions))
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);a=p.parse_args();verify(a.data)
