"""Camera-only orange/red cone assist. This is a visual rule, not the learned CNN."""
import time
import cv2
import numpy as np

cv2.setNumThreads(1)
SPEC='orange_red_cones_v3_braking_on_predicted_path'


def cones(image):
    hsv=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2HSV)
    h,s,v=cv2.split(hsv)
    mask=(((h<=19)|(h>=170))&(s>=135)&(v>=75)).astype(np.uint8)*255
    mask[:40]=0
    n,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    boxes=[]
    for x,y,w,height,area in stats[1:]:
        if height>=4 and area>=6 and .15<=w/height<=1.6 and area/(w*height)>=.25:
            boxes.append(dict(x=int(x),y=int(y),w=int(w),h=int(height),bottom=int(y+height),cx=float(x+w/2),area=int(area)))
    return sorted(boxes,key=lambda b:b['bottom'],reverse=True)


class ConeGuard:
    def __init__(self):
        self.reset()

    def reset(self):
        self.side=0.
        self.until=0.
        self.status='clear'
        self.boxes=[]
        self.interventions=0
        self.brake=False

    def apply(self,image,steering,throttle,now=None):
        now=time.monotonic() if now is None else now
        self.boxes=cones(image)
        self.brake=False
        danger=None
        for box in self.boxes:
            bottom=box['bottom']
            # Project the current turn instead of treating every cone in the
            # image centre as an obstacle. This remains a heuristic, not depth.
            centre=80+steering*max(0,100-bottom)*.7
            margin=6+max(0,bottom-50)*.22
            if bottom>=49 and abs(box['cx']-centre)<margin+box['w']/2:
                danger=box
                break
        previous=self.status
        self.status='clear'
        if danger:
            self.until=now+.5
            self.status='slowing_for_cone'
            throttle=min(throttle,.10)
            if danger['bottom']>=62:
                self.brake=True
                throttle=0.
                self.status='obstacle_stop'
        elif now<self.until:
            self.status='slowing_for_cone'
            throttle=min(throttle,.10)
        if self.status!='clear' and previous=='clear':self.interventions+=1
        return steering,throttle
