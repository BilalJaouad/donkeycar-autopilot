"""Final held-out evaluation and portable model ZIP. Never select models on test."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import torch
from .kaggle_network import network
from .kaggle_train import Frames,evaluate,fingerprint


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--cpu',action='store_true');a=p.parse_args()
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
    data=Frames(a.data/'test');reports={};included=[]
    for name in ('teacher','student'):
        path=a.runs/name/'best.pt';ckpt=torch.load(path,map_location='cpu',weights_only=True)
        if ckpt.get('smoke_test'):raise ValueError('A smoke-test model must not be exported for driving.')
        if ckpt['dataset_hashes']!={s:fingerprint(a.data/s) for s in ('train','validation','test')}:raise ValueError('Dataset changed')
        model=network(ckpt['architecture']).to(device);model.load_state_dict(ckpt['state_dict'])
        metrics,pred=evaluate(model,data,device)
        reports[name]=dict(test=metrics,validation=ckpt['validation'],epoch=ckpt['epoch'],sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        reports[name]['excluded_tracks']={}
        for holdout in sorted((a.data/'excluded').glob('*')) if (a.data/'excluded').exists() else []:
            held=Frames(holdout)
            if set(held.scenes)&set(ckpt['scenes']):raise ValueError('Excluded track leaked into known scenes')
            held_metrics,_=evaluate(model,held,device)
            reports[name]['excluded_tracks'][holdout.name]=held_metrics
        report=path.parent/'test_metrics.json';report.write_text(json.dumps(reports[name],indent=2))
        np.savez_compressed(path.parent/'test_predictions.npz',predictions=pred,targets=data.labels,mask=data.masks)
        included.extend([path,report,path.parent/'test_predictions.npz',path.parent/'history.json',path.parent/'config.json'])
    summary=a.runs/'RESULTATS.json';summary.write_text(json.dumps(reports,indent=2));included.append(summary)
    manifest={p.relative_to(a.runs).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in included}
    target=a.runs.parent/'donkey-models-return.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for path in included:z.write(path,path.relative_to(a.runs).as_posix())
        z.writestr('SHA256.json',json.dumps(manifest,indent=2))
        z.writestr('RETOUR-WINDOWS.txt','Importer avec IMPORTER_MODELES_KAGGLE.cmd. Tester le teacher dans Unity avant activation. Les erreurs photo ne certifient pas la conduite ni l evitement des obstacles.\n')
    print(json.dumps(reports,indent=2));print(f'EXPORT: {target}',flush=True)


if __name__=='__main__':main()
