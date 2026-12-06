"""Load a pure learned continuous-acceleration policy from its saved checkpoint."""
from pathlib import Path
import numpy as np
import torch
from train import load_actor

class ContinuousPolicy:
    def __init__(self,checkpoint):
        self.checkpoint=Path(checkpoint)
        self.actor=load_actor(self.checkpoint)
        self.observation_dim=len(self.actor.encoder.center)
        schemas={49:'ego4_neighbor5x9_real_v2',89:'ego4_neighbor5x9_localmap20_v1',
                 94:'ego4_neighbor10x9_real_v1',98:'ego4_neighbor10x9_localization4_v1',
                 114:'ego4_neighbor10x11_motion_v1',134:'ego4_neighbor10x9_localmap20_v1'}
        self.observation_schema='ego4_yaw_neighbor10x9_real_v1' if self.actor.yaw_obs else schemas[self.observation_dim]
        self.action_unit='m/s^2'
        self.action_limits=(-4.,4.)
    def __call__(self,observation):
        x=np.asarray(observation,dtype=np.float32)
        scalar=x.ndim==1
        if scalar:x=x[None]
        if x.ndim!=2 or x.shape[1]!=self.observation_dim or not np.isfinite(x).all():
            raise ValueError(f'Expected finite observations with last dimension {self.observation_dim}')
        values=self.actor.command(x)
        return float(values[0]) if scalar else values

def load_policy(checkpoint):
    return ContinuousPolicy(checkpoint)

