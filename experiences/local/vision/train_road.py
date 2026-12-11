"""Fit a sklearn model on road geometry extracted from photos only."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error

from .road_features import extract,FEATURE_SPEC

ROOT=Path(__file__).resolve().parents[1]


def features(path,augment=False):
    data=np.load(path)
    x=np.stack([extract(im) for im in data['images']])
    y=data['steering']
    if augment:
        mirrored=np.stack([extract(im[:,::-1].copy()) for im in data['images']])
        x=np.concatenate([x,mirrored]);y=np.concatenate([y,-y])
    return x,y


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'datasets'/'vision-v2')
    parser.add_argument('--output',type=Path,default=ROOT/'models'/'road-v3')
    parser.add_argument('--cruise-throttle',type=float,default=.16)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'best.joblib').exists():
        raise FileExistsError('Choisir un nouveau dossier modele.')
    prepared=args.dataset/'prepared'
    audit=json.loads((prepared/'audit.json').read_text(encoding='utf-8'))
    start=time.monotonic()
    x,y=features(prepared/'train.npz',False)
    xv,yv=features(prepared/'validation.npz')
    print(f'Features: train={x.shape}, validation={xv.shape}',flush=True)
    model=ExtraTreesRegressor(n_estimators=128,max_depth=20,min_samples_leaf=4,
        max_features=1.0,n_jobs=4,random_state=42)
    model.fit(x,y)
    pred=model.predict(xv)
    metrics=dict(validation=dict(mae=float(mean_absolute_error(yv,pred)),
        rmse=float(np.sqrt(mean_squared_error(yv,pred))),straight_baseline_mae=float(np.abs(yv).mean())),
        elapsed_seconds=time.monotonic()-start,features=x.shape[1],train_samples=len(y),
        augmented_samples=len(y),dataset=str(args.dataset.resolve()),
        train_manifest_sha256=hashlib.sha256((prepared/'train.jsonl').read_bytes()).hexdigest(),
        algorithm='ExtraTreesRegressor',scope='Yellow centerline geometry from RGB; no telemetry input',
        cruise_throttle=args.cruise_throttle)
    joblib.dump(dict(model=model,feature_spec=FEATURE_SPEC,scene=audit['scene'],cruise_throttle=args.cruise_throttle,metrics=metrics),args.output/'best.joblib',compress=3)
    (args.output/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':
    main()
