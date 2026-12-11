"""The same image preprocessing is used in training and driving."""
import numpy as np
import json
import time
from collections import deque
from pathlib import Path
import torch
from PIL import Image
from torch import nn

PREPROCESS = dict(input_shape=[120, 160, 3], crop_top=24, width=96, height=64,
                  color='RGB', normalization='float32 / 255 - 0.5')


def active_checkpoint():
    models = Path(__file__).resolve().parents[1]/'models'
    pointer = models/'active.json'
    relative = json.loads(pointer.read_text(encoding='utf-8'))['path'] if pointer.exists() else 'vision-v1/best.pt'
    checkpoint = (models/relative).resolve()
    if not checkpoint.is_relative_to(models.resolve()):
        raise ValueError('Le modele actif doit etre dans le dossier models.')
    return checkpoint


def load_pilot(path):
    if Path(path).suffix == '.joblib':
        from .road_features import RoadPilot
        return RoadPilot(path)
    return Pilot(path)


def preprocess(image):
    array = np.asarray(image)
    if array.shape != (120, 160, 3):
        raise ValueError(f'Camera attendue 120x160x3, recue {array.shape}')
    resized = Image.fromarray(array.astype(np.uint8)).crop((0, 24, 160, 120)).resize((96, 64), Image.Resampling.BILINEAR)
    return np.asarray(resized).copy()


class SteeringCNN(nn.Module):
    def __init__(self, outputs=1, frames=1):
        super().__init__()
        self.outputs=outputs
        self.net = nn.Sequential(
            nn.Conv2d(3*frames, 16, 5, stride=2), nn.ReLU(),
            nn.Conv2d(16, 24, 5, stride=2), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 48, 3), nn.ReLU(), nn.Flatten(),
            nn.Linear(48 * 4 * 8, 64), nn.ReLU(), nn.Dropout(.1),
            nn.Linear(64, outputs), nn.Tanh())

    def forward(self, images):
        values=self.net(images)
        return values.squeeze(1) if self.outputs==1 else values


class Pilot:
    def __init__(self, path):
        torch.set_num_threads(2)
        self.version = Path(path).parent.name
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['preprocess'] != PREPROCESS:
            raise ValueError('Pretraitement incompatible avec ce modele.')
        self.frames = checkpoint.get('frames',1)
        self.history = deque(maxlen=60)
        if checkpoint.get('architecture','steering_cnn')!='steering_cnn':
            from .kaggle_network import network
            self.model=network(checkpoint['architecture']).eval()
        else:
            self.model = SteeringCNN(checkpoint.get('outputs',1), self.frames).eval()
        self.model.load_state_dict(checkpoint['state_dict'])
        self.representation=checkpoint.get('representation','rgb')
        if self.representation not in ('rgb','lane_maps_v1'):
            raise ValueError('Representation visuelle inconnue.')
        self.throttle = checkpoint['throttle']
        self.cruise_throttle=checkpoint.get('cruise_throttle')
        self.throttle_policy=checkpoint.get('throttle_policy','preview_v1')
        self.preview_angle=0.
        self.scene = checkpoint['scene']
        self.scenes = checkpoint.get('scenes',[self.scene])
        self.initial_throttle = self.throttle
        self.guard = None
        if checkpoint.get('cone_assist',False):
            from .obstacles import ConeGuard,SPEC,SPEC_V4
            if checkpoint.get('cone_assist_spec') not in (SPEC,SPEC_V4):
                raise ValueError('Version de l assistance visuelle incompatible avec le checkpoint.')
            self.guard=ConeGuard(red_core=checkpoint.get('cone_assist_spec')==SPEC_V4)
        self.brake=False
        self.raw_angle=0.

    def reset(self):
        self.history.clear()
        self.throttle = self.initial_throttle
        if self.guard: self.guard.reset()
        self.brake=False

    @torch.inference_mode()
    def predict(self, image, timestamp=None):
        prepared=preprocess(image)
        if self.representation=='lane_maps_v1':
            from .lane_maps import lane_maps
            prepared=lane_maps(prepared)
        now = time.monotonic() if timestamp is None else timestamp
        if self.history and (now-self.history[-1][0] > .5 or now < self.history[-1][0]):
            self.reset()
        self.history.append((now,prepared))
        from .temporal import history_indices
        indices=history_indices(np.array([item[0] for item in self.history]),len(self.history)-1,self.frames)
        stack=np.concatenate([self.history[i][1] for i in indices],axis=2)
        values = torch.from_numpy(stack).permute(2, 0, 1).unsqueeze(0).float() / 255. - .5
        output=self.model(values)[0]
        result = float(output[0] if output.ndim else output)
        self.preview_angle=float(output[1]) if output.ndim and len(output)>1 else result
        if not np.isfinite([result,self.preview_angle]).all():
            raise ValueError('Prediction non finie.')
        if self.cruise_throttle is not None:
            from .control import throttle_command
            self.throttle=throttle_command(self.throttle,self.cruise_throttle,result,
                result if getattr(self,'throttle_policy',None)=='steering_v1' else self.preview_angle)
        self.raw_angle=result
        if self.guard:
            result,self.throttle=self.guard.apply(image,result,self.throttle,now)
            self.brake=self.guard.brake
        return result
