"""GPU teacher; the existing SteeringCNN is the fast CPU student."""
import torch
from torch import nn


class Residual(nn.Module):
    def __init__(self,cin,cout,stride=1):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.GroupNorm(8,cout),nn.SiLU(),
            nn.Conv2d(cout,cout,3,1,1,bias=False),nn.GroupNorm(8,cout))
        self.skip=nn.Identity() if cin==cout and stride==1 else nn.Conv2d(cin,cout,1,stride,bias=False)

    def forward(self,x):
        return torch.nn.functional.silu(self.body(x)+self.skip(x))


class TemporalResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,32,5,2,2,bias=False),nn.GroupNorm(8,32),nn.SiLU(),
            Residual(32,32),Residual(32,64,2),Residual(64,64),Residual(64,128,2),Residual(128,128),
            Residual(128,256,2),Residual(256,256),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(1024,256),nn.SiLU(),nn.Dropout(.2),nn.Linear(256,2),nn.Tanh())

    def forward(self,x):
        b,_,h,w=x.shape
        z=self.encoder(x.reshape(b*3,3,h,w)).reshape(b,3,256)
        return self.head(torch.cat([z.flatten(1),z[:,2]-z[:,0]],dim=1))


def network(architecture):
    if architecture=='temporal_residual_v1':return TemporalResidualCNN()
    if architecture=='steering_cnn':
        from .model import SteeringCNN
        return SteeringCNN(outputs=2,frames=3)
    raise ValueError(f'Unknown architecture: {architecture}')
