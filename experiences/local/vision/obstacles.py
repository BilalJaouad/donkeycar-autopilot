"""Camera-only orange/red cone assist. This is a visual rule, not the learned CNN."""
import time
import cv2
import numpy as np

cv2.setNumThreads(1)
SPEC='orange_red_cones_v3_braking_on_predicted_path'
SPEC_V4='orange_red_cones_v4_red_core'


def cones(image, red_core=False, shadow=False):
    hsv=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2HSV)
    h,s,v=cv2.split(hsv)
    mask=(((h<=19)|(h>=170))&(s>=135)&(v>=75)).astype(np.uint8)*255
    if shadow:
        # Monaco cone bases appear burgundy in shade. Keep the yellow centre line excluded.
        shaded = ((h >= 163) | (h <= 7)) & (s >= 76) & (v >= 48)
        mask[shaded] = 255
    mask[:40]=0
    n,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    boxes=[]
    for x,y,w,height,area in stats[1:]:
        if height>=4 and area>=6 and .15<=w/height<=1.6 and area/(w*height)>=.25:
            if red_core:
                # Keep the full orange component, but reject yellow road paint.
                region=mask[y:y+height,x:x+w]>0
                hue=h[y:y+height,x:x+w]
                if np.mean(((hue<=12)|(hue>=(163 if shadow else 170)))[region]) < .5:
                    continue
            boxes.append(dict(x=int(x),y=int(y),w=int(w),h=int(height),bottom=int(y+height),cx=float(x+w/2),area=int(area)))
    return sorted(boxes,key=lambda b:b['bottom'],reverse=True)


class ConeGuard:
    def __init__(self, red_core=False):
        self.red_core=red_core
        self.spec=SPEC_V4 if red_core else SPEC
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
        self.boxes=cones(image, self.red_core)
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


class CompetitionConeGuard(ConeGuard):
    """Image-space passing offset with a committed side while a cone approaches."""
    spec = 'competition_cones_v1'

    def __init__(self, early_slowdown=False):
        self.early_slowdown = early_slowdown
        super().__init__(red_core=True)
        self.spec = 'competition_cones_v1'

    def apply(self, image, steering, throttle, now=None):
        now = time.monotonic() if now is None else now
        self.boxes = cones(image, red_core=True, shadow=True)
        self.brake = False
        for box in self.boxes:
            depth = box['bottom'] - 42.7
            if depth < (4 if self.early_slowdown else 5):
                continue
            # Project onto the ground plane used by the reference driver.
            ahead = min(3., 15.2/depth)
            lateral = (box['cx']-80)*ahead/69.5
            offset = lateral - .5*1.5*steering*min(1.2,ahead)**2
            if self.early_slowdown and abs(offset) < .48 and ahead > .85:
                throttle = min(throttle, .08)
            if abs(offset) > .31:
                continue
            if now >= self.until:
                self.side = -1. if offset >= 0 else 1.
                self.interventions += 1
            self.until = now + .25
            self.status = 'passing_cone'
            correction = self.side * min(.58, (.32-abs(offset))*1.9) / max(.7,ahead)
            if abs(steering) > .15 and steering * correction < 0:
                # A cone on the inside of a bend must not reverse the turn into the wall.
                correction = self.side * min(abs(correction), .48 * abs(steering))
            correction = float(np.clip(correction, -.30, .30))
            return float(np.clip(steering+correction,-1,1)), min(throttle,.06 if self.early_slowdown else .17)
        self.status = 'clear'
        return steering, min(throttle,.19) if now < self.until else throttle

class MonacoPassingGuard(CompetitionConeGuard):
    """Follow a passing line relative to the painted centre stripe on Monaco."""
    spec = 'monaco_stripe_passing_v1'

    def __init__(self):
        super().__init__()
        self.spec = type(self).spec

    def apply(self, image, steering, throttle, now=None):
        now = time.monotonic() if now is None else now
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        stripe = cv2.inRange(hsv, (16, 65, 75), (38, 255, 255))
        def centre(row):
            pixels = np.where(stripe[max(0,row-1):row+2].sum(0) >= 510)[0]
            if len(pixels) < 2 or len(pixels) > 35:
                return None
            return float(np.median(pixels))

        target = centre(59)
        if target is None:
            return super().apply(image, steering, throttle, now)
        # Camera projection shared with the calibrated reference driver.
        depth = 15.2 / (59-42.7)
        line_angle = np.clip(2*(target-80)/(69.5*depth*1.5), -1., 1.)
        base = steering
        self.boxes = cones(image, red_core=True, shadow=True)
        self.status = 'clear'
        for box in self.boxes:
            bottom = box['bottom']
            if bottom < 48:
                continue
            ahead = 15.2/(bottom-42.7)
            stripe_at_cone = centre(min(115,bottom))
            if stripe_at_cone is None:
                return super().apply(image, steering, throttle, now)
            offset = (box['cx']-stripe_at_cone)*ahead/69.5
            if abs(offset) >= .37:
                continue
            if now >= self.until:
                self.side = -1. if offset >= 0 else 1.
                self.interventions += 1
            self.until = now + .40
            self.status = 'passing_cone'
            shift = self.side * np.clip(.37 + self.side*offset, .08, .37)
            # Shift the steering target onto the passing line as the cone approaches.
            weight = np.clip((2.8-ahead)/1.45, 0., 1.)
            correction = 2*shift*weight/(1.5*depth**2)
            angle = steering + np.clip(.25*(line_angle-steering) + correction, -.32, .32)
            return float(np.clip(angle,-1,1)), min(.16, throttle)
        if now < self.until:
            throttle = min(throttle,.19)
        return float(np.clip(base,-1,1)), throttle
