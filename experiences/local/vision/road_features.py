"""Image-only road-marking features, deliberately independent of road texture."""
from pathlib import Path
import cv2
import joblib
import numpy as np

from .model import preprocess

ROWS = np.arange(23,64,4)
FEATURE_SPEC='yellow_tophat_tracking_v3'


def extract(prepared_rgb, debug=False):
    hsv = cv2.cvtColor(np.asarray(prepared_rgb,dtype=np.uint8),cv2.COLOR_RGB2HSV)
    rgb=np.asarray(prepared_rgb,dtype=np.float32)
    yellow=np.maximum(0,np.minimum(rgb[:,:,0],rgb[:,:,1])-rgb[:,:,2]).astype(np.uint8)
    contrast=cv2.morphologyEx(yellow,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
    mask = ((hsv[:,:,0]>=18)&(hsv[:,:,0]<=37)&(hsv[:,:,1]>65)&(hsv[:,:,2]>60)&(contrast>13)&(yellow>25)).astype(np.uint8)
    mask[:20] = 0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    if n>1:
        scores=np.array([(s[3]**1.5)*(s[4]**.5)/(max(1,s[2])**.25) if s[3]>=4 and s[4]>=5 else 0 for s in stats[1:]])
        keep=np.r_[False,scores>max(1,scores.max()*.2)]
        mask=keep[labels].astype(np.uint8)
    points = []
    present = []
    previous = 48.
    have_previous = False
    for row in ROWS[::-1]:
        counts = mask[max(20,row-1):min(64,row+2)].sum(axis=0)
        xs = np.where(counts>0)[0]
        groups = np.split(xs,np.where(np.diff(xs)>2)[0]+1) if len(xs) else []
        choices = [(float(np.average(g,weights=counts[g])),int(counts[g].sum())) for g in groups if 1<=len(g)<=18]
        if have_previous:
            choices=[p for p in choices if abs(p[0]-previous)<22]
        if choices:
            x,weight = min(choices,key=lambda p:abs(p[0]-previous)-min(p[1],10)*.2)
            previous = x
            have_previous = True
            points.append(x/47.5-1)
            present.append(1.)
        else:
            points.append(np.nan)
            present.append(0.)
    points = np.array(points[::-1])
    present = np.array(present[::-1])
    valid = np.isfinite(points)
    if valid.sum() >= 2:
        vr,vp=ROWS[valid],points[valid]
        filled=np.interp(ROWS,vr,vp)
        filled[ROWS<vr[0]]=vp[0]+(ROWS[ROWS<vr[0]]-vr[0])*(vp[1]-vp[0])/(vr[1]-vr[0])
        filled[ROWS>vr[-1]]=vp[-1]+(ROWS[ROWS>vr[-1]]-vr[-1])*(vp[-1]-vp[-2])/(vr[-1]-vr[-2])
        filled=np.clip(filled,-2,2)
        geometry=np.interp([20,30,40,50,63],ROWS,filled)
    elif valid.sum() == 1:
        filled = np.full(len(ROWS),points[valid][0])
        geometry = np.full(5,points[valid][0])
    else:
        filled = np.zeros(len(ROWS))
        geometry = np.zeros(5)
    features = np.concatenate([filled,present,np.diff(filled),geometry]).astype(np.float32)
    if debug:
        return features,mask,filled,present
    return features


class RoadPilot:
    def __init__(self,path):
        # Load only locally trained/trusted joblib checkpoints (pickle format).
        checkpoint=joblib.load(path)
        if checkpoint.get('feature_spec') != FEATURE_SPEC:
            raise ValueError('Ancien prototype de caracteristiques non compatible. Reentrainer avec vision.train_road.')
        self.model=checkpoint['model']
        self.model.n_jobs=1
        self.scene=checkpoint['scene']
        self.version=Path(path).parent.name
        self.framework='scikit-learn'
        self.cruise_throttle=checkpoint.get('cruise_throttle',.16)
        self.throttle=self.cruise_throttle
        self.confidence=0.

    def predict(self,image):
        features=extract(preprocess(image))
        self.confidence=float(features[len(ROWS):2*len(ROWS)].mean())
        angle=float(self.model.predict(features[None])[0])
        if not np.isfinite(angle):
            raise ValueError('Prediction non finie')
        # Visual speed policy. Neither speed nor CTE is an input.
        target=max(.11,self.cruise_throttle*(1-.65*min(1,abs(angle))))
        if self.confidence < .3:
            target=0.
        self.throttle=min(target,self.throttle+.008)
        return float(np.clip(angle,-1,1))
