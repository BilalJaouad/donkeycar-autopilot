"""Two-GPU DDP + FP16 training, teacher/student distillation, resumable saves."""
import argparse,contextlib,hashlib,json,math,os,random,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset,DataLoader,Sampler
from .kaggle_network import network
from .model import PREPROCESS
from .obstacles import SPEC


TARGETS = ('mini_monaco', 'roboracingleague_1')


def temporal_decor(x):
    import torch.nn.functional as F
    frames = x.reshape(3, 3, *x.shape[-2:])
    h, w = frames.shape[-2:]
    # Pivot around the optical axis at the cropped camera horizon.
    horizon = 2 * ((42.7 - 24) / 96) - 1
    angle = float(torch.empty(()).uniform_(-3, 3)) * math.pi / 180
    scale = float(torch.empty(()).uniform_(.96, 1))
    c, s = scale * math.cos(angle), scale * math.sin(angle)
    matrix = x.new_tensor([[c, -s*h/w, s*h/w*horizon], [s*w/h, c, horizon*(1-c)]])
    grid = F.affine_grid(matrix.expand(3,-1,-1), frames.shape, align_corners=False)
    frames = F.grid_sample(frames, grid, padding_mode='border', align_corners=False)
    grey = (frames * x.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    frames = grey + (frames-grey) * (.90 + .20*torch.rand(()))
    frames = ((frames-.5)*(.85+.30*torch.rand(()))+.5)*(.85+.30*torch.rand(()))
    frames = frames.clamp(0,1).pow(.90+.20*torch.rand(()))
    if torch.rand(()) < .4:
        yy,xx = torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
        band = (xx + yy*(torch.rand(())-.5) - torch.rand(())*w).abs() < w*.12
        frames *= 1-band*(.1+.18*torch.rand(()))
    if torch.rand(()) < .2:
        frames = F.avg_pool2d(F.pad(frames,(1,1,1,1),mode='replicate'),3,stride=1)
    frames += torch.randn(1,1,h,w)*.006
    if torch.rand(()) < .2:
        row,col = int(torch.randint(h-4,())),int(torch.randint(w-6,()))
        frames[:,:,row:row+4,col:col+6] = .45
    return frames.clamp(0,1).reshape_as(x)


class Frames(Dataset):
    def __init__(self,folder,augment=False,flip=True,strength='light'):
        self.folder=Path(folder);self.augment=augment;self.images=None
        self.flip,self.strength=flip,strength
        self.probability = .2
        self.labels=np.load(self.folder/'labels.npy');self.masks=np.load(self.folder/'masks.npy')
        self.history=np.load(self.folder/'history.npy')
        self.rows=[json.loads(l) for l in (self.folder/'manifest.jsonl').read_text().splitlines()]
        self.scenes=np.array([r['scene'] for r in self.rows])

    def __len__(self):return len(self.labels)

    def __getstate__(self):
        state=self.__dict__.copy();state['images']=None;return state

    def __getitem__(self,i):
        if self.images is None:self.images=np.load(self.folder/'images.npy',mmap_mode='r')
        x=np.concatenate([self.images[j] for j in self.history[i]],axis=2).copy()
        x=torch.from_numpy(x).permute(2,0,1).float()/255
        y=torch.from_numpy(self.labels[i].copy());mask=torch.from_numpy(self.masks[i].copy())
        if self.augment and self.strength in ('none','mirror','decor','target_light'):
            if self.strength != 'none' and torch.rand(()) < self.probability:
                if self.flip and torch.rand(()) < .5:
                    x, y = x.flip([2]), -y
                if self.strength == 'target_light':
                    x = (x * (.94 + .12 * torch.rand(()))).clamp(0, 1)
                if self.strength == 'decor':
                    x = temporal_decor(x)
        elif self.augment:
            if self.flip and torch.rand(())<.5:x=torch.flip(x,[2]);y=-y
            x=(x*(.8+.4*torch.rand(()))+(torch.rand(())-.5)*.1).clamp(0,1)
            if self.strength in ('light','strong'):
                level=1 if self.strength=='light' else 2
                # Spatial effects shared across all causal frames, preserving
                # road geometry and the steering target.
                if torch.rand(())<.4:
                    yy,xx=torch.meshgrid(torch.arange(x.shape[1]),torch.arange(x.shape[2]),indexing='ij')
                    shadow=(xx+torch.rand(())*48-24>yy*(torch.rand(())*2-1)).float()
                    x=x*(1-shadow*(.1+torch.rand(())*.15*level))
                if torch.rand(())<.2:x=torch.nn.functional.avg_pool2d(x[None],3,1,1)[0]
                x=(x+torch.randn_like(x)*(.005*level)).clamp(0,1)
        return x-.5,y,mask,i


class BalancedSampler(Sampler):
    def __init__(self,data,rank=0,world=1,seed=42,fraction=1.):
        self.rank=rank;self.world=world;self.seed=seed;self.epoch=0
        allowed=np.ones(len(data),dtype=bool)
        if fraction<1:
            allowed[:]=False
            rng=np.random.default_rng(seed)
            for scene in sorted(set(data.scenes)):
                sessions=sorted({r['session'] for r in data.rows if r['scene']==scene})
                rng.shuffle(sessions);chosen=set(sessions[:max(1,math.ceil(len(sessions)*fraction))])
                allowed|=np.array([r['scene']==scene and r['session'] in chosen for r in data.rows])
        mode = getattr(data, 'strength', 'basic')
        if mode == 'target_light':
            allowed &= np.isin(data.scenes, TARGETS)
        self.size=math.ceil(int(allowed.sum())/world);weights=np.zeros(len(data),dtype=np.float64)
        for scene in sorted(set(data.scenes)):
            selected=np.flatnonzero((data.scenes==scene)&allowed)
            if not len(selected):continue
            bins=np.digitize(np.abs(data.labels[selected,0]),[.05,.15,.3,.6])
            w=1/np.sqrt(np.bincount(bins)[bins]);weights[selected]=w/w.sum() * (1.75 if scene in TARGETS and mode in ('none','mirror','decor') else 1.)
        self.weights=torch.from_numpy(weights)

    def __len__(self):return self.size

    def __iter__(self):
        g=torch.Generator().manual_seed(self.seed+self.epoch)
        all_indices=torch.multinomial(self.weights,self.size*self.world,True,generator=g)
        return iter(all_indices[self.rank::self.world].tolist())


def fingerprint(folder):
    return hashlib.sha256((Path(folder)/'manifest.jsonl').read_bytes()).hexdigest()


@torch.inference_mode()
def evaluate(model,data,device,batch=128):
    model.eval();values=[]
    for x,y,mask,i in DataLoader(data,batch_size=batch,shuffle=False,num_workers=0):
        values.append(model(x.to(device)).float().cpu().numpy())
    pred=np.concatenate(values);error=np.abs(pred-data.labels)
    per_scene={str(scene):dict(samples=int((data.scenes==scene).sum()),mae=float(error[data.scenes==scene,0].mean()),
        baseline_mae=float(np.abs(data.labels[data.scenes==scene,0]).mean())) for scene in sorted(set(data.scenes))}
    preview=data.masks[:,1]>0
    metrics=dict(mae=float(error[:,0].mean()),rmse=float(np.sqrt(((pred[:,0]-data.labels[:,0])**2).mean())),
        p95_error=float(np.quantile(error[:,0],.95)),per_scene=per_scene,
        macro_mae=float(np.mean([r['mae'] for r in per_scene.values()])),
        preview_mae=float(error[preview,1].mean()) if preview.any() else None)
    sessions=np.array([r['session'] for r in data.rows])
    per_session={str(s):dict(scene=str(data.scenes[np.flatnonzero(sessions==s)[0]]),samples=int((sessions==s).sum()),mae=float(error[sessions==s,0].mean())) for s in sorted(set(sessions))}
    metrics['per_session']=per_session
    metrics['session_mae_mean']=float(np.mean([v['mae'] for v in per_session.values()]))
    metrics['session_mae_std']=float(np.std([v['mae'] for v in per_session.values()]))
    return metrics,pred


def atomic_save(value,path):
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--architecture',choices=['temporal_residual_v1','steering_cnn'],default='temporal_residual_v1')
    p.add_argument('--epochs',type=int,default=60);p.add_argument('--batch',type=int,default=128,help='Batch per GPU')
    p.add_argument('--workers',type=int,default=2);p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--patience',type=int,default=12);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--teacher',type=Path);p.add_argument('--resume',action='store_true')
    p.add_argument('--init-from',type=Path,help='Fine-tune compatible weights on a NEW dataset; optimizer starts fresh.')
    p.add_argument('--no-flip',action='store_true')
    p.add_argument('--augmentation',choices=['basic','light','strong','none','mirror','decor','target_light'],default='basic')
    p.add_argument('--session-fraction',type=float,default=1.)
    p.add_argument('--distill-weight',type=float,default=.3)
    p.add_argument('--cpu',action='store_true');p.add_argument('--max-batches',type=int,default=0,help='Smoke-test only')
    a=p.parse_args()
    if min(a.epochs,a.batch,a.patience)<1 or a.workers<0:raise ValueError('Invalid training settings')
    if not 0<a.session_fraction<=1 or not 0<=a.distill_weight<=1:raise ValueError('Invalid fraction/weight')
    world=int(os.environ.get('WORLD_SIZE','1'));rank=int(os.environ.get('RANK','0'));local=int(os.environ.get('LOCAL_RANK','0'))
    cuda=not a.cpu and torch.cuda.is_available()
    if not a.cpu and not cuda:raise RuntimeError('CUDA absent. Select GPU T4 x2 in Kaggle, or --cpu for a smoke test.')
    device=torch.device(f'cuda:{local}' if cuda else 'cpu')
    if cuda:torch.cuda.set_device(local)
    torch.set_num_threads(2)
    if world>1:dist.init_process_group('nccl' if cuda else 'gloo')
    random.seed(a.seed+rank);np.random.seed(a.seed+rank);torch.manual_seed(a.seed+rank)
    train=Frames(a.data/'train',True,not a.no_flip,a.augmentation);val=Frames(a.data/'validation')
    audit=json.loads((a.data/'audit.json').read_text())
    from .obstacles import SPEC_V4
    guard_spec=SPEC_V4 if audit.get('fresh_only') else SPEC
    stamps={s:fingerprint(a.data/s) for s in ('train','validation','test')}
    model=network(a.architecture).to(device)
    init_hash=None
    if a.init_from:
        initial=torch.load(a.init_from,map_location='cpu',weights_only=True)
        if initial['architecture']!=a.architecture or initial['preprocess']!=PREPROCESS or initial.get('frames')!=3 or initial.get('smoke_test'):
            raise ValueError('Incompatible fine-tuning checkpoint')
        init_hash=hashlib.sha256(a.init_from.read_bytes()).hexdigest()
        if not a.resume:model.load_state_dict(initial['state_dict'],strict=True)
    teacher=None;teacher_hash=None
    if a.teacher:
        checkpoint=torch.load(a.teacher,map_location='cpu',weights_only=True)
        if checkpoint['dataset_hashes']!=stamps:raise ValueError('Teacher dataset mismatch')
        teacher=network(checkpoint['architecture']).to(device).eval();teacher.load_state_dict(checkpoint['state_dict'])
        for v in teacher.parameters():v.requires_grad_(False)
        teacher_hash=hashlib.sha256(a.teacher.read_bytes()).hexdigest()
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=3)
    scaler=torch.amp.GradScaler('cuda',enabled=cuda)
    a.out.mkdir(parents=True,exist_ok=True)
    last=a.out/'last.pt';start=1;best=float('inf');stale=0;history=[]
    if (a.out/'best.pt').exists() and not a.resume:raise FileExistsError('Use a new output folder or --resume.')
    if a.resume:
        saved=torch.load(last,map_location='cpu',weights_only=True)
        if saved['dataset_hashes']!=stamps or saved['architecture']!=a.architecture or saved.get('teacher_sha256')!=teacher_hash:
            raise ValueError('Resume configuration/dataset mismatch')
        if saved.get('init_sha256')!=init_hash:raise ValueError('Resume initialization mismatch')
        expected=dict(fraction=a.session_fraction,flip=not a.no_flip,augmentation=a.augmentation,distill_weight=a.distill_weight,seed=a.seed)
        if saved.get('training_settings',expected)!=expected:raise ValueError('Resume experiment settings mismatch')
        if len(saved['rng_by_rank'])!=world:raise ValueError('Resume with the same GPU/process count')
        model.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer'])
        # optimizer.load_state_dict moves moments to parameter devices.
        scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        start=saved['epoch']+1;best=saved['best_score'];stale=saved['stale'];history=saved['history']
        rng=saved['rng_by_rank'][rank];torch.set_rng_state(rng['cpu']);random.setstate(rng['python'])
        if cuda:torch.cuda.set_rng_state(rng['cuda'],device)
    raw=model
    wrapped=DDP(model,device_ids=[local] if cuda else None) if world>1 else model
    sampler=BalancedSampler(train,rank,world,a.seed,a.session_fraction)
    loader=DataLoader(train,batch_size=a.batch,sampler=sampler,num_workers=a.workers,pin_memory=cuda,persistent_workers=False)
    loss_fn=nn.SmoothL1Loss(beta=.1,reduction='none')
    if rank==0:print(json.dumps(dict(device=str(device),world_size=world,global_batch=a.batch*world,parameters=sum(v.numel() for v in raw.parameters()),training_samples=len(train))),flush=True)
    started=time.monotonic()
    for epoch in range(start,a.epochs+1):
        if stale>=a.patience:break
        train.probability = min(.85, .20 + .65*(epoch-1)/max(1,a.epochs//2))
        wrapped.train();sampler.epoch=epoch;total=torch.zeros(2,device=device)
        for step,(x,y,mask,i) in enumerate(loader):
            if a.max_batches and step>=a.max_batches:break
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True);mask=mask.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16) if cuda else contextlib.nullcontext():
                prediction=wrapped(x)
                supervised=(loss_fn(prediction,y)*mask).sum()/mask.sum().clamp_min(1)
                loss=supervised
                if teacher is not None:
                    with torch.no_grad():soft=teacher(x)
                    loss=(1-a.distill_weight)*supervised+a.distill_weight*loss_fn(prediction,soft).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(raw.parameters(),5.);scaler.step(optimizer);scaler.update()
            total+=torch.tensor([float(loss.detach())*len(x),len(x)],device=device)
        if world>1:dist.all_reduce(total);dist.barrier()
        metrics=None
        if rank==0:metrics,_=evaluate(raw,val,device,a.batch)
        decision=[metrics]
        if world>1:dist.broadcast_object_list(decision,src=0)
        metrics=decision[0]
        score = (sum(metrics['per_scene'][s]['mae'] for s in TARGETS)/len(TARGETS)
                 if a.augmentation == 'target_light' else metrics['macro_mae'])
        scheduler.step(score)
        improved=score<best
        if improved:best=score;stale=0
        else:stale+=1
        row=dict(epoch=epoch,loss=float(total[0]/total[1]),validation=metrics,elapsed_seconds=time.monotonic()-started,lr=optimizer.param_groups[0]['lr'])
        history.append(row)
        rng=dict(cpu=torch.get_rng_state(),python=random.getstate(),cuda=torch.cuda.get_rng_state(device) if cuda else None)
        rngs=[None]*world
        if world>1:dist.all_gather_object(rngs,rng)
        else:rngs=[rng]
        if rank==0:
            checkpoint=dict(format_version=1,state_dict={k:v.detach().cpu() for k,v in raw.state_dict().items()},
                architecture=a.architecture,preprocess=PREPROCESS,frames=3,outputs=2,representation='rgb',
                scene=audit['scenes'][0],scenes=audit['scenes'],throttle=audit.get('initial_throttle',.16),cruise_throttle=audit.get('throttle',.16),
                throttle_policy=audit.get('throttle_policy','preview_v1'),
                cone_assist=True,cone_assist_spec=guard_spec,dataset_hashes=stamps,validation=metrics,epoch=epoch,
                teacher_sha256=teacher_hash,torch_version=str(torch.__version__),seed=a.seed,
                init_sha256=init_hash,
                training_settings=dict(fraction=a.session_fraction,flip=not a.no_flip,augmentation=a.augmentation,distill_weight=a.distill_weight,seed=a.seed),
                smoke_test=bool(a.max_batches))
            if improved:atomic_save(checkpoint,a.out/'best.pt')
            atomic_save(dict(checkpoint,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
                best_score=best,stale=stale,history=history,rng_by_rank=rngs),last)
            (a.out/'history.json').write_text(json.dumps(history,indent=2))
            (a.out/'config.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},indent=2))
            print(json.dumps(row),flush=True)
        if world>1:dist.barrier()
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
