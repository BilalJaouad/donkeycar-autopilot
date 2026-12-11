"""Train on CPU or CUDA; choose checkpoints ONLY from validation sessions."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .model import PREPROCESS, SteeringCNN

ROOT = Path(__file__).resolve().parents[1]


def transfer_weights(model,checkpoint):
    target=model.state_dict()
    for name,value in checkpoint['state_dict'].items():
        if name not in target: raise ValueError('Architecture de transfert incompatible.')
        if value.shape==target[name].shape:
            target[name]=value
        elif name=='net.0.weight' and value.shape[1]==3 and target[name].shape[1]==9:
            target[name]=value.repeat(1,3,1,1)/3
        elif name=='net.12.weight' and value.shape[0]==1 and target[name].shape[0]==2:
            target[name]=value.repeat(2,1)
        elif name=='net.12.bias' and value.shape[0]==1 and target[name].shape[0]==2:
            target[name]=value.repeat(2)
        else: raise ValueError(f'Transfert incompatible : {name}')
    model.load_state_dict(target)


class Images(Dataset):
    def __init__(self, path, augment=False, representation='rgb', future=False, frames=1):
        with np.load(path) as data:
            self.images = data['images'].copy()
            self.labels = data['steering'].copy()
        if representation=='lane_maps_v1':
            from .lane_maps import lane_maps
            for i in range(len(self.images)):
                self.images[i]=lane_maps(self.images[i])
        self.indices=np.arange(len(self.labels))[:,None]
        self.scenes=None
        manifest=Path(path).with_suffix('.jsonl')
        if manifest.exists():
            self.rows=[json.loads(l) for l in manifest.read_text(encoding='utf-8').splitlines()]
            self.scenes=np.array([row.get('scene','unknown') for row in self.rows])
        if future or frames>1:
            rows=self.rows
            groups={}
            for i,row in enumerate(rows):groups.setdefault(row['session'],[]).append(i)
            preview=self.labels.copy()
            self.indices=np.repeat(np.arange(len(self.labels))[:,None],frames,axis=1)
            from .temporal import history_indices
            for indices in groups.values():
                indices=sorted(indices,key=lambda i:rows[i]['seconds'])
                times=np.array([rows[i]['seconds'] for i in indices])
                segment_start=0
                for pos,i in enumerate(indices):
                    if pos and times[pos]-times[pos-1]>.5: segment_start=pos
                    self.indices[i]=np.asarray(indices)[np.maximum(segment_start,history_indices(times,pos,frames))]
                    later=min(len(indices)-1,int(np.searchsorted(times,times[pos]+.35)))
                    preview[i]=self.labels[indices[later]]
            if future:
                self.labels=np.stack([self.labels,preview],axis=1)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        stacked=np.concatenate([self.images[i] for i in self.indices[index]],axis=2)
        x = torch.from_numpy(stacked).permute(2,0,1).float() / 255.
        y = self.labels[index].copy()
        if self.augment:
            if torch.rand(()) < .5:
                x = torch.flip(x, [2])
                y = -y
            x = (x * (.85 + .3*torch.rand(())) + (torch.rand(())-.5)*.08).clamp(0,1)
        return x - .5, torch.tensor(y, dtype=torch.float32)


@torch.inference_mode()
def evaluate(model, dataset, device):
    model.eval()
    predictions = []
    for x, _ in DataLoader(dataset, batch_size=128):
        predictions.extend(model(x.to(device)).cpu().tolist())
    all_pred = np.array(predictions)
    pred=all_pred[:,0] if all_pred.ndim==2 else all_pred
    labels = dataset.labels[:,0] if dataset.labels.ndim==2 else dataset.labels
    errors = np.abs(pred-labels)
    turns = np.abs(labels) > .1
    metrics = dict(mae=float(errors.mean()), rmse=float(np.sqrt(np.mean((pred-labels)**2))),
        p95_abs_error=float(np.quantile(errors,.95)), samples=len(labels),
        turn_mae=float(errors[turns].mean()) if turns.any() else None,
        straight_baseline_mae=float(np.abs(labels).mean()))
    if dataset.labels.ndim==2 and all_pred.ndim==2:
        metrics['preview_mae']=float(np.abs(all_pred[:,1]-dataset.labels[:,1]).mean())
    if dataset.scenes is not None:
        metrics['per_scene']={str(scene):dict(samples=int((dataset.scenes==scene).sum()),
            mae=float(errors[dataset.scenes==scene].mean()),
            baseline_mae=float(np.abs(labels[dataset.scenes==scene]).mean())) for scene in sorted(set(dataset.scenes))}
    return metrics, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets' / 'vision-v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'models' / 'vision-v1')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', choices=['cpu','cuda','auto'], default='auto')
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--test', action='store_true', help='Evaluer le test reserve seulement apres choix final du modele.')
    parser.add_argument('--representation',choices=['rgb','lane_maps_v1'],default='rgb')
    parser.add_argument('--future',action='store_true',help='Seconde sortie: volant anticipe a 0,35 s pour ralentir avant les virages.')
    parser.add_argument('--frames',type=int,choices=[1,3],default=1)
    parser.add_argument('--cone-assist',action='store_true',help='Activer une aide visuelle orange/rouge independante du CNN au deploiement.')
    parser.add_argument('--transfer',type=Path,help='Initialiser depuis un checkpoint compatible (dont RGB 1 image vers RGB 3 images).')
    parser.add_argument('--cruise-throttle',type=float)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error('epochs, batch-size et patience doivent etre positifs.')
    if args.cruise_throttle is not None and not .1 <= args.cruise_throttle <= .35:
        parser.error('cruise-throttle doit etre entre 0.1 et 0.35.')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device)
    prepared = args.dataset / 'prepared'
    audit = json.loads((prepared / 'audit.json').read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'best.pt').exists():
        raise FileExistsError('Ce dossier contient deja un modele. Choisir un nouveau --output pour conserver les resultats.')
    train = Images(prepared / 'train.npz', augment=True,representation=args.representation,future=args.future,frames=args.frames)
    validation = Images(prepared / 'validation.npz',representation=args.representation,future=args.future,frames=args.frames)
    bins = np.digitize(np.abs(train.labels[:,0] if args.future else train.labels), [.05,.15,.3,.6])
    counts = np.bincount(bins)
    weights = 1 / np.sqrt(counts[bins])
    if train.scenes is not None:
        # Give each circuit equal expected weight even when short sessions stop early.
        for scene in set(train.scenes):
            selection=train.scenes==scene
            weights[selection]/=weights[selection].sum()
    sampler = WeightedRandomSampler(torch.as_tensor(weights), len(train), replacement=True,
                                    generator=torch.Generator().manual_seed(42))
    loader = DataLoader(train, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    model = SteeringCNN(outputs=2 if args.future else 1,frames=args.frames).to(device)
    transfer=None
    if args.transfer:
        initial=torch.load(args.transfer,map_location='cpu',weights_only=True)
        if initial['preprocess']!=PREPROCESS or initial.get('representation','rgb')!=args.representation:
            raise ValueError('Representation ou pretraitement du transfert incompatible.')
        transfer_weights(model,initial)
        transfer=dict(path=str(args.transfer.resolve()),sha256=hashlib.sha256(args.transfer.read_bytes()).hexdigest(),
            train_manifest_sha256=initial.get('train_manifest_sha256'))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=.5)
    loss_fn = torch.nn.SmoothL1Loss(beta=.1)
    best = float('inf')
    stale = 0
    history = []
    start = time.monotonic()
    fingerprint = hashlib.sha256((prepared / 'train.jsonl').read_bytes()).hexdigest()
    for epoch in range(1, args.epochs+1):
        model.train()
        loss_sum = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x),y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(y)
        metrics, _ = evaluate(model, validation, device)
        score=float(np.mean([s['mae'] for s in metrics['per_scene'].values()])) if metrics.get('per_scene') else metrics['mae']
        metrics['selection_mae_macro_scene']=score
        scheduler.step(score)
        row = dict(epoch=epoch, train_loss=loss_sum/len(train), validation=metrics,
                   seconds=round(time.monotonic()-start,2), lr=optimizer.param_groups[0]['lr'])
        history.append(row)
        print(json.dumps(row), flush=True)
        if score < best:
            best, stale = score, 0
            from .obstacles import SPEC
            torch.save(dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, preprocess=PREPROCESS,
                cone_assist_spec=SPEC if args.cone_assist else None,
                transfer=transfer,
                code_sha256={name:hashlib.sha256((ROOT/'vision'/name).read_bytes()).hexdigest() for name in ('train.py','model.py','temporal.py','obstacles.py')},
                representation=args.representation,frames=args.frames,scenes=audit.get('scenes',[audit['scene']]),cone_assist=args.cone_assist,
                outputs=2 if args.future else 1,cruise_throttle=args.cruise_throttle,
                throttle=audit['throttle'], scene=audit['scene'], epoch=epoch, validation=metrics,
                train_manifest_sha256=fingerprint, seed=42, torch_version=str(torch.__version__)), args.output / 'best.pt')
        else:
            stale += 1
        (args.output / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        if stale >= args.patience:
            break
    checkpoint = torch.load(args.output / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    result = dict(best_epoch=checkpoint['epoch'], validation=checkpoint['validation'], device=device,
        dataset=str(args.dataset.resolve()),
        transfer=transfer,
        elapsed_seconds=time.monotonic()-start, parameters=sum(p.numel() for p in model.parameters()),
        train_manifest_sha256=fingerprint, train_samples=len(train), dataset_audit=audit,
        torch_version=str(torch.__version__), representation=args.representation, frames=args.frames, cone_assist=args.cone_assist, outputs=2 if args.future else 1,
        cruise_throttle=args.cruise_throttle,hyperparameters=dict(epochs=args.epochs, batch_size=args.batch_size,
        seed=42, optimizer='AdamW', loss='SmoothL1 beta=0.1', augmentation='horizontal flip with negated steering, brightness'),
        scope=f'Steering from {args.frames} consecutive camera images; simulator only; adaptive throttle from predicted turn if enabled.')
    if args.test:
        test = Images(prepared / 'test.npz',representation=args.representation,future=args.future,frames=args.frames)
        result['test'], pred = evaluate(model,test,device)
        np.savez_compressed(args.output / 'test_predictions.npz', prediction=pred, steering=test.labels[:,0] if test.labels.ndim==2 else test.labels)
    (args.output / 'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='dataset_audit'},indent=2),flush=True)


if __name__ == '__main__':
    main()
