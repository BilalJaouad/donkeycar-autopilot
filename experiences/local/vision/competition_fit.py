"""Tune the temporal steering head on clean laps and benchmark the race checkpoint in Unity."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1] / 'datasets' / 'competition-v1'
PROFILES = {'mini_monaco': (3.5, 5.4), 'roboracingleague_1': (6.8, 7.6)}
from .kaggle_network import network
from .temporal import history_indices


def examples(path, encoder):
    with np.load(path, allow_pickle=False) as data:
        report = json.loads(str(data['report']))
        if report['reason'] != 'complete' or report.get('route_fraction', 0) < 1 or report['peak_roll'] >= 22:
            return None
        times, images = data['times'], data['images']
        angles = torch.tensor(data['labels'][:, 0], dtype=torch.float32)
    with torch.no_grad():
        vectors = torch.cat([encoder(torch.from_numpy(batch).permute(0,3,1,2).float()/255-.5)
                             for batch in np.array_split(images, max(1, (len(images)+15)//16))])
    frames = vectors[np.stack([history_indices(times, i) for i in range(len(times))])]
    future = np.searchsorted(times, times+.35)
    valid = future < len(times)
    future = np.minimum(future, len(times)-1)
    valid &= times[future]-times < .45
    features = torch.cat([frames.flatten(1), frames[:,2]-frames[:,0]], dim=1)
    return features[valid], torch.stack([angles,angles[future]],dim=1)[valid]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(3)
    ck = torch.load(args.base, map_location='cpu', weights_only=True)
    model = network(ck['architecture']).eval()
    model.load_state_dict(ck['state_dict'])
    train, val = [], []
    files = {'train': [], 'validation': []}
    for scene in PROFILES:
        fresh = sorted(ROOT.glob(scene+'-*.npz'))
        if not fresh:
            raise RuntimeError('No qualified race lap for '+scene)
        old = sorted((ROOT.parent/'pid-cones-v4'/'sessions').glob(scene+'-*.npz'))
        # Replay only original training sessions. Reserve the last fresh lap for validation.
        replay = [p for p in old if int(p.stem.split('-')[-1]) % 8 not in (1,2)][:3]
        if len(fresh)<2:
            raise RuntimeError('Need two independent competition laps for '+scene)
        for path in replay + fresh:
            sample = examples(path, model.encoder)
            if sample is None:
                continue
            held_out = path == fresh[-1]
            (val if held_out else train).append(sample)
            files['validation' if held_out else 'train'].append(str(path))
    x, y = (torch.cat(v) for v in zip(*train))
    def score():
        with torch.no_grad():
            return float(torch.stack([(model.head(v)[:,0]-label[:,0]).abs().mean() for v,label in val]).mean())
    baseline = best = score()
    best_weights = copy.deepcopy(model.head.state_dict())
    opt = torch.optim.AdamW(model.head.parameters(), lr=.00004)
    # The encoder stays frozen; its cached outputs are identical to online inference.
    for _ in range(12):
        for indices in torch.randperm(len(x)).split(64):
            error = torch.nn.functional.smooth_l1_loss(model.head(x[indices]), y[indices], beta=.08)
            opt.zero_grad()
            error.backward()
            opt.step()
        metric = score()
        if metric < best:
            best, best_weights = metric, copy.deepcopy(model.head.state_dict())
    model.head.load_state_dict(best_weights)
    args.out.mkdir(parents=True, exist_ok=True)
    record = dict(base_sha256=hashlib.sha256(args.base.read_bytes()).hexdigest(),
                  base_mae=baseline, selected_mae=best, sessions=files, training_samples=len(x))
    ck.update(state_dict=model.state_dict(), cruise_throttle=.34, throttle_policy='preview_v1',
              competition_finetune=record)
    torch.save(ck,args.out/'best.pt')
    from .obstacles import CompetitionConeGuard
    torch.save(dict(ck, cone_assist_spec=CompetitionConeGuard.spec), args.out/'monaco.pt')
    torch.save(dict(ck, cruise_throttle=.42, throttle_policy='competition_preview'), args.out/'epita-fast.pt')
    (args.out/'fit.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)

if __name__ == '__main__':
    main()

